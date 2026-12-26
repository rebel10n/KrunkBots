/*
 * kn_policy.c - the decision half of the krunker.io bot.
 *
 * The transport (c/kn_krunker.c) owns the socket, the shard writer and the
 * per-tick C2S "q" window. This module owns the DECISION: it keeps the peer
 * table, builds the canonical 48-dimensional KRBOT1 observation vector
 * (kr-bots/src/features.rs, byte-for-byte the same normalization) and runs the
 * shared Rust policy core (crates/kr_bot_core) to produce the aim / move /
 * fire / reload control values.
 *
 * Everything is pure C11 except the policy core, which is a Rust staticlib
 * with a C ABI (crates/kr_bot_core/include/kr_bot_core.h).
 */

#define _POSIX_C_SOURCE 200809L
#include "kn_policy.h"
#include "kn_map_los.h"
#include "kn_nav_parity.h"

#include <dirent.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <time.h>

#include "kn_common.h"
#include "kn_explore.h"
#include "kr_bot_core.h"

#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC optimize("fp-contract=off")
#else
#pragma STDC FP_CONTRACT OFF
#endif

/* The official map JSONs (KrunkNative/assets/maps/official/<NN>_<slug>.json).
 * Override with KN_MAP_DIR. */
#define KN_MAP_DEFAULT_DIR "/home/dev/src/KrunkNative/assets/maps/official"
/* The horizontal ray probe distance: kr-server/src/simbots.rs RAY_PROBE_MAX_DIST = 25.0.
 * The rays_8 feature is normalized by it, so it must match the training
 * distribution exactly or the policy reads a different scale than it trained on. */
#define KN_RAY_MAX_DIST 25.0
/* The eye height above the feet: kr-server/src/sim.rs PLAYER_EYE_HEIGHT = 9.5. */
#define KN_EYE_HEIGHT 9.5
/* The crouched eye height: kr-server/src/sim.rs CROUCH_EYE_HEIGHT = 6.5. */
#define KN_CROUCH_EYE_HEIGHT 6.5
/* The player body height: kr-server/src/sim.rs PLAYER_HEIGHT = 11.0. The enemy's
 * aim point is y + adjusted_height() * frac, and adjusted_height() is
 * height - COMBAT_HEAD_SCALE + COMBAT_HEAD_SCALE * head_mlt = 11.0 for a
 * standard player (head_mlt = 1.0). */
#define KN_PLAYER_HEIGHT 11.0
/* The enemy aim height fraction for a Pro profile (headshot_bias = true):
 * 0.86 when the target is on the ground and slow, else 0.78. Matches
 * harness/src/bin/collect_real_map_rollouts.rs:600 and
 * kr-server/src/simbots.rs:1814 (lead_aim_angles). */
#define KN_AIM_FRAC_HEAD 0.86
#define KN_AIM_FRAC_BODY 0.78
/* The enemy aim point switches to the head fraction below this speed. */
#define KN_AIM_FAST_SPEED 15.0

/*
 * The reaction latency gate (kr-bots/src/humanize.rs ReactionLatencyConfig).
 * The training rollout collector (harness/src/bin/collect_real_map_rollouts.rs)
 * sets has_enemy AND enemy_los to `perceived = has_los && reacted`, so the
 * policy only ever sees an enemy after the reaction timer has expired.
 *
 * Same config as the collector: base_s = max(Pro reaction_delay_s, 0.130),
 * log_mu = ln(0.085) (the Rust field is ALREADY a logarithm), log_sigma = 0.32,
 * min 0.150 s, max 0.420 s, and a 0.250 s reacquire grace.
 */
#define KN_REACT_BASE_S 0.080f
#define KN_REACT_LOG_MU (-2.995732273553991f) /* ln(0.050) as f32 */
#define KN_REACT_LOG_SIGMA 0.25f
#define KN_REACT_MIN_S 0.095f
#define KN_REACT_MAX_S 0.195f
#define KN_REACT_GRACE_S 0.250f

/* ------------------------------------------------------------------ */
/* Constants that mirror kr-bots/src/features.rs                        */
/* ------------------------------------------------------------------ */

#define KN_POS_SCALE 100.0f
#define KN_VEL_SCALE 100.0f
#define KN_SPEED_SCALE 120.0f
#define KN_SLIDE_TIMER_SCALE 0.35f
#define KN_PITCH_SCALE 1.5707963267948966f /* PI / 2 */
#define KN_ENEMY_REL_POS_SCALE 100.0f
#define KN_ENEMY_REL_VEL_SCALE 50.0f
#define KN_ENEMY_DIST_SCALE 100.0f
#define KN_ENEMY_YAW_ERR_SCALE 3.1415926535897932f /* PI */
#define KN_ENEMY_PITCH_ERR_SCALE 1.5707963267948966f /* PI / 2 */
#define KN_WEAPON_CLASS_SCALE 15.0f
#define KN_WEAPON_RANGE_SCALE 200.0f
#define KN_BHOP_CHAIN_SCALE 10.0f
#define KN_THREAT_YAW_ERR_SCALE 3.1415926535897932f /* PI */
#define KN_GOAL_DIST_SCALE 100.0f
#define KN_GOAL_YAW_ERR_SCALE 3.1415926535897932f
#define KN_AIR_TIME_SCALE 2.0f
#define KN_NEXT_TURN_WEIGHT 0.25f

/* Canonical kinematics / tactical state constants matching
 * harness/src/bin/offline_lobby_farm.rs and python/trainer.py. */
#define KN_STRAFE_PHASE_RATE 2.8
#define KN_TWO_PI 6.28318530717958647692
#define KN_STUCK_TRIGGER_S 0.45
#define KN_DAMAGE_MEMORY_S 2.5
#define KN_LOW_HP_RETREAT_RATIO 0.35f
#define KN_LOW_AMMO_SAFE_RELOAD_RATIO 0.25f

/* Aim rates (rad/s) and the fire gate, tuned for responsive tracking with zero overshoot. */
#define KN_AIM_YAW_RATE 9.5
#define KN_AIM_PITCH_RATE 7.0
#define KN_AIM_FIRE_GATE_RAD 0.105
#define KN_MAX_PITCH 0.78

/* ADS engagement cones and sprint release threshold.
 * Acquire is tighter than hold so ADS stays steady without flicker while tracking. */
#define KN_ADS_ACQUIRE_YAW_RAD 0.45
#define KN_ADS_HOLD_YAW_RAD 0.60
#define KN_ADS_ACQUIRE_PITCH_RAD 0.35
#define KN_ADS_HOLD_PITCH_RAD 0.45
#define KN_ADS_MAX_HSPD 180.0

/* Critically-damped smooth camera controller bounds. */
#define KN_EXPLORE_MAX_PITCH 0.12
#define KN_CAM_EXPLORE_OMEGA_Y 10.0
#define KN_CAM_EXPLORE_OMEGA_P 8.0
#define KN_CAM_EXPLORE_MAX_VEL_Y 5.5
#define KN_CAM_EXPLORE_MAX_VEL_P 1.5
#define KN_CAM_EXPLORE_MAX_ACC_Y 42.0
#define KN_CAM_EXPLORE_MAX_ACC_P 14.0
#define KN_CAM_EXPLORE_MAX_JERK_Y 420.0
#define KN_CAM_EXPLORE_MAX_JERK_P 140.0

#define KN_CAM_COMBAT_OMEGA_Y 20.0
#define KN_CAM_COMBAT_OMEGA_P 18.0
#define KN_CAM_COMBAT_MAX_VEL_Y 13.5
#define KN_CAM_COMBAT_MAX_VEL_P 9.0
#define KN_CAM_COMBAT_MAX_ACC_Y 140.0
#define KN_CAM_COMBAT_MAX_ACC_P 90.0
#define KN_CAM_COMBAT_MAX_JERK_Y 2400.0
#define KN_CAM_COMBAT_MAX_JERK_P 1600.0

/* Combat target lock hysteresis: stick to locked enemy until dead or LOS lost > 0.35s. */
#define KN_TARGET_LOCK_LOST_S 0.35

/* Single-direction obstacle clearance latch. */
#define KN_CLEAR_MIN_S 0.50
#define KN_CLEAR_TRIGGER_DIST 7.0
#define KN_CLEAR_RELEASE_DIST 14.0

#define KN_NAV_MAX_WP 32
#define KN_PEN_MAX 12
#define KN_PEN_TTL_S 10.0
#define KN_NAV_STUCK_WINDOW_S 0.60
#define KN_NAV_STUCK_DISP 4.0
#define KN_SLIDEHOP_CLEAR_DIST 30.0

/* ------------------------------------------------------------------ */
/* State                                                               */
/* ------------------------------------------------------------------ */

/*
 * The deterministic PRNG that draws the reaction delay.
 *
 * This is a bit-for-bit port of kr-bots/src/humanize.rs SeededRng:
 *   next_u64: xorshift64 (x ^= x>>12; x ^= x<<25; x ^= x>>27) then
 *             x.wrapping_mul(0x2545F4914F6CDD1D).
 *   next_f32: (next_u64() >> 40) as f32 / (1u32 << 24) as f32.
 * A zero seed is remapped to 0x9E3779B97F4A7C15.
 */
typedef struct {
    uint64_t state;
} kn_rng_t;

typedef struct {
    int active_has_target;
    int32_t last_target_id;
    double lost_target_elapsed_s;
    double reaction_remaining_s;
    double last_drawn_delay_s;
    unsigned int draws;
} kn_react_t;

/* Re-entrant per-bot policy state. Multiple contexts may share an immutable
 * kn_map_t via shared_map and share the loaded kr_bot_core weights. */
struct kn_policy_ctx {
    int ready;
    int32_t self_sid;
    kn_policy_peer_t peers[KN_POLICY_MAX_PEERS];
    int peer_count;

    /* The last decision, kept so the transport can read the jump / crouch / ads bits. */
    int last_jump;
    int last_crouch;
    int last_ads;
    int32_t ads_target_sid;
    const char *last_ads_reason;
    uint64_t ads_ticks_total;
    uint64_t ads_on_ticks;
    uint64_t ads_blk_no_target;
    uint64_t ads_blk_no_los;
    uint64_t ads_blk_weapon;
    uint64_t ads_blk_reload;
    uint64_t ads_blk_close;
    uint64_t ads_blk_far;
    uint64_t ads_blk_angle;
    uint64_t ads_blk_move;

    /* The absolute view angles the policy drives towards. */
    double want_yaw;
    double want_pitch;
    int want_valid;

    /* Critically-damped smooth camera controller state. */
    double yaw_vel;
    double pitch_vel;
    double yaw_acc;
    double pitch_acc;

    /* Combat target lock hysteresis (prevents flick-oscillation between enemies). */
    int32_t locked_target_sid;
    double locked_target_lost_s;

    /* Single-direction obstacle clearance latch (prevents left/right ping-pong). */
    int clear_active;
    int clear_move_dir;
    double clear_timer_s;
    int clear_sign;

    /* Loaded official map geometry for LOS and rays_8. */
    kn_map_t map;
    const kn_map_t *shared_map; /* borrowed immutable map when non-NULL */
    int map_loaded;
    int loaded_map_index;

    kn_rng_t rng;
    kn_react_t react;
    int32_t target_sid;
    /* The last tick delta in seconds, fed to the reaction gate and obs state. */
    double last_dt_s;
    uint64_t inferences;
    double semi_fire_timer_s;
    int did_jump; /* 1-frame landing jump-key release/re-press (bot_move.c) */

    /* Per-tick enemy LOS cache shared by pick_enemy_hysteresis, build_obs,
     * and kn_policy_ctx_input so each tick runs one LOS segment check. */
    int32_t los_cache_sid;
    int los_cache_valid;
    int los_cache_visible;
    double los_cache_aim_pt[3];
    double los_cache_self_pos[3];
    int los_cache_self_crouch;
    double los_cache_enemy_pos[3];
    int los_cache_enemy_crouch;
    double los_cache_enemy_aim_frac;
    int last_reacted;

    /* Per-bot kinematics and tactical state for o[38..47]. */
    double air_time;
    double ground_time;
    int prev_on_ground;
    int prev_on_ground_valid;
    float bhop_chain;
    double strafe_phase;
    double last_pos[3];
    int last_pos_valid;
    double stuck_s;
    double stuck_window_s;
    double stuck_anchor[3];
    int stuck_anchor_valid;
    double escape_pos[3];
    double escape_timer_s;
    double prev_self_hp;
    int prev_self_hp_valid;
    double last_damaged_from[3];
    int has_damaged_from;
    double damage_memory_s;
    double last_seen_enemy_pos[3];
    int has_last_seen_enemy;
    double last_seen_age_s;
    double goal_pos[3];
    int goal_valid;
    float next_turn_angle;
    /* Live behavior-quality state: visited-cell frontier, active corner-clearing,
     * anti-stationary recovery, and shared 38-mode objective handler from kn_explore.h. */
    uint8_t visited_grid[32][32];
    int visited_cells;
    double low_spd_s;
    double corner_sweep_phase;
    uint32_t mode_id;

    /* A* navigation path, patrol waypoint, and per-ctx stuck cell penalties. */
    double nav_path[KN_NAV_MAX_WP][3];
    int nav_path_len;
    int nav_path_idx;
    double nav_goal_cache[3];
    int nav_goal_cached;
    double nav_repath_s;
    double patrol_goal[3];
    int patrol_valid;
    double patrol_age_s;
    uint32_t patrol_seed;
    double pen_pts[KN_PEN_MAX][3];
    double pen_ttl[KN_PEN_MAX];
    int pen_count;
    double nav_stuck_window_s;
    double nav_stuck_anchor[3];
    int nav_stuck_anchor_valid;
    double nav_escape_s;
    double nav_escape_yaw;
    int nav_escape_count;
    double prev_look_yaw;
    double nav_prev_wp[3];
    int nav_prev_wp_valid;

    /* Zero-wallhack squad blackboard (borrowed via shared_squad when non-NULL,
     * otherwise owned_squad is used) and last macro tactical spine decision. */
    kn_squad_blackboard_t owned_squad;
    kn_squad_blackboard_t *shared_squad;
    kn_squad_decision_t last_squad_dec;
    double flank_side;
    double flank_timer_s;
    int32_t last_damage_enemy_sid;
};

/* Reference count for the process-wide immutable kr_bot_core weights. */
static int g_core_refs = 0;
/* 1 when loaded KRBOT1 model has untrained/near-zero W1 columns on o[38..47]
 * (pre-Wave-1 obs contract) or KN_POLICY_LEGACY_OBS=1 is set. */
static int g_legacy_zero_tail_obs = 0;
/* Hot-reload state for champion.krbot (zero-restart pickup on atomic rename). */
static char g_weights_path[512] = {0};
static char g_weights_sha256[65] = {0};
static time_t g_weights_mtime = 0;
static off_t g_weights_size = 0;
static ino_t g_weights_ino = 0;
static time_t g_last_reload_check = 0;
static uint64_t g_weights_reloads = 0;

static void kn_policy_record_weights_meta(const char *path) {
    struct stat st;
    if (stat(path, &st) == 0) {
        g_weights_mtime = st.st_mtime;
        g_weights_size = st.st_size;
        g_weights_ino = st.st_ino;
    }
    if (!kn_sha256_file(path, g_weights_sha256)) {
        snprintf(g_weights_sha256, sizeof(g_weights_sha256), "unknown");
    }
    snprintf(g_weights_path, sizeof(g_weights_path), "%.511s", path);
    g_last_reload_check = time(NULL);
}

static int detect_legacy_tail_obs(const char *path) {
    const char *force_legacy = getenv("KN_POLICY_LEGACY_OBS");
    if (force_legacy && strcmp(force_legacy, "1") == 0) {
        return 1;
    }
    if (!path || !*path) return 0;
    FILE *wf = fopen(path, "rb");
    if (!wf) return 0;
    int legacy = 0;
    unsigned char hdr[KN_KRBOT1_HEADER_BYTES];
    if (fread(hdr, 1, sizeof(hdr), wf) == sizeof(hdr) &&
        memcmp(hdr, "KRBOT1\0\0", 8) == 0) {
        float row[48];
        double max_col_sq = 0.0;
        double col_sq[10] = {0};
        int ok = 1;
        for (int h = 0; h < 128; h++) {
            if (fread(row, sizeof(float), 48, wf) != 48) {
                ok = 0;
                break;
            }
            for (int j = 0; j < 10; j++) {
                double v = (double)row[38 + j];
                col_sq[j] += v * v;
            }
        }
        if (ok) {
            for (int j = 0; j < 10; j++) {
                if (col_sq[j] > max_col_sq) max_col_sq = col_sq[j];
            }
            if (sqrt(max_col_sq) < 0.05) {
                legacy = 1;
            }
        }
    }
    fclose(wf);
    return legacy;
}

static int kn_weights_header_valid(const char *path, off_t size) {
    if (size < (off_t)KN_KRBOT1_HEADER_BYTES) return 0;
    FILE *f = fopen(path, "rb");
    if (!f) return 0;
    unsigned char hdr[KN_KRBOT1_HEADER_BYTES];
    size_t n = fread(hdr, 1, sizeof(hdr), f);
    fclose(f);
    if (n != sizeof(hdr)) return 0;
    if (memcmp(hdr, "KRBOT1\0\0", 8) == 0) {
        return size >= (off_t)KN_KRBOT1_FILE_BYTES;
    }
    if (memcmp(hdr, "KRBOT2\0\0", 8) == 0) {
        return size > (off_t)KN_KRBOT1_HEADER_BYTES;
    }
    return 0;
}

static void kn_policy_maybe_hot_reload(void) {
    if (!g_weights_path[0]) return;
    time_t now = time(NULL);
    if (now - g_last_reload_check < 2) return;
    g_last_reload_check = now;
    struct stat st;
    if (stat(g_weights_path, &st) != 0) return;
    if (st.st_mtime == g_weights_mtime && st.st_size == g_weights_size && st.st_ino == g_weights_ino) return;
    if (!kn_weights_header_valid(g_weights_path, st.st_size)) return;
    char new_sha[65] = {0};
    if (!kn_sha256_file(g_weights_path, new_sha)) return;
    if (strcmp(new_sha, g_weights_sha256) == 0) {
        g_weights_mtime = st.st_mtime;
        g_weights_ino = st.st_ino;
        return;
    }
    if (kr_bot_core_load_krbot_file(g_weights_path) == KR_BOT_OK) {
        g_legacy_zero_tail_obs = detect_legacy_tail_obs(g_weights_path);
        char old_sha[65];
        snprintf(old_sha, sizeof(old_sha), "%s", g_weights_sha256);
        snprintf(g_weights_sha256, sizeof(g_weights_sha256), "%s", new_sha);
        g_weights_mtime = st.st_mtime;
        g_weights_size = st.st_size;
        g_weights_ino = st.st_ino;
        g_weights_reloads++;
        fprintf(stderr,
                "[kn_policy] hot-reloaded weights %s: %.16s -> %.16s (legacy_tail=%d reloads=%llu)\n",
                g_weights_path, old_sha, g_weights_sha256, g_legacy_zero_tail_obs,
                (unsigned long long)g_weights_reloads);
        fflush(stderr);
    }
}

/* Backward-compatible default context backing the kn_policy_* wrappers. */
static kn_policy_ctx_t g_default_ctx = {
    .self_sid = -1,
    .loaded_map_index = -1,
    .target_sid = -1,
    .last_dt_s = 0.05,
};

static inline const kn_map_t *ctx_active_map(const kn_policy_ctx_t *ctx) {
    if (ctx->shared_map) return ctx->shared_map;
    if (ctx->map_loaded) return &ctx->map;
    return NULL;
}

/* The deterministic PRNG (a port of kr-bots/src/humanize.rs SeededRng). */
static void kn_rng_seed(kn_rng_t *r, uint64_t seed) {
    r->state = (seed == 0) ? 0x9E3779B97F4A7C15ULL : seed;
}

static uint64_t kn_rng_next_u64(kn_rng_t *r) {
    uint64_t x = r->state;
    x ^= x >> 12;
    x ^= x << 25;
    x ^= x >> 27;
    r->state = x;
    return x * 0x2545F4914F6CDD1DULL;
}

/* Uniform f32 in [0, 1). */
static double kn_rng_next_f64(kn_rng_t *r) {
    uint64_t v = kn_rng_next_u64(r) >> 40;
    return (double)(uint32_t)v / 16777216.0;
}

/* Where the champion KRBOT weights live when the transport does not say. */
#define KN_POLICY_DEFAULT_WEIGHTS \
    "/var/lib/krunkbots/models/champion.krbot"

/* ------------------------------------------------------------------ */
/* Small helpers                                                       */
/* ------------------------------------------------------------------ */

static float clamp_finite(float x, float min, float max) {
    if (!isfinite(x)) return 0.0f;
    if (x < min) return min;
    if (x > max) return max;
    return x;
}

static double wrap_pi(double d) {
    while (d > 3.14159265358979323846) d -= 6.28318530717958647692;
    while (d < -3.14159265358979323846) d += 6.28318530717958647692;
    return d;
}

static double clamp_d(double x, double lo, double hi) {
    if (!isfinite(x)) return 0.0;
    if (x < lo) return lo;
    if (x > hi) return hi;
    return x;
}

/* Critically-damped 2nd-order camera axis step with optimal braking profile,
 * bounded acceleration/jerk/velocity, and exact anti-overshoot clamping. */
static double kn_cam_step_axis(double err, double *vel, double *acc,
                               double omega, double max_vel, double max_acc,
                               double max_jerk, double dt) {
    if (!isfinite(err) || !(dt > 0.0)) return 0.0;
    if (fabs(err) < 1e-4 && fabs(*vel) < 1e-3) {
        *vel = 0.0;
        *acc = 0.0;
        return err;
    }
    /* Compute desired velocity using the critically-damped linear law near
     * target and the time-optimal braking curve far from target so bounded
     * acceleration never causes saturated-PD limit-cycle oscillation. */
    double v_lin = 0.85 * omega * err;
    double v_brake = sqrt(2.0 * max_acc * fabs(err));
    if (v_brake > max_vel) v_brake = max_vel;
    double v_des = (fabs(v_lin) < v_brake) ? v_lin : copysign(v_brake, err);
    double a_des = clamp_d((v_des - *vel) / dt, -max_acc, max_acc);
    double da_max = max_jerk * dt;
    double da = clamp_d(a_des - *acc, -da_max, da_max);
    *acc += da;
    *vel = clamp_d(*vel + (*acc) * dt, -max_vel, max_vel);
    double delta = (*vel) * dt;
    if (err * delta > 0.0 && fabs(delta) >= fabs(err)) {
        delta = err;
        *vel = 0.0;
        *acc = 0.0;
    }
    return delta;
}

static kn_policy_peer_t *peer_by_sid(kn_policy_ctx_t *ctx, int32_t sid) {
    for (int i = 0; i < ctx->peer_count; i++) {
        if (ctx->peers[i].sid == sid) return &ctx->peers[i];
    }
    return NULL;
}

/* ------------------------------------------------------------------ */
/* Public API (context + backward-compatible wrappers)                 */
/* ------------------------------------------------------------------ */

kn_policy_ctx_t *kn_policy_ctx_create(void) {
    kn_policy_ctx_t *ctx = (kn_policy_ctx_t *)calloc(1, sizeof(kn_policy_ctx_t));
    if (!ctx) return NULL;
    ctx->self_sid = -1;
    ctx->loaded_map_index = -1;
    ctx->target_sid = -1;
    ctx->locked_target_sid = -1;
    ctx->locked_target_lost_s = 0.0;
    ctx->clear_sign = 1;
    ctx->react.last_target_id = -1;
    ctx->last_dt_s = 0.05;
    kn_squad_board_reset(&ctx->owned_squad, 0);
    ctx->shared_squad = NULL;
    memset(&ctx->last_squad_dec, 0, sizeof(ctx->last_squad_dec));
    ctx->last_squad_dec.focus_sid = -1;
    ctx->last_squad_dec.trade_target_sid = -1;
    ctx->last_squad_dec.zero_wallhack_active = 1;
    ctx->flank_side = 1.0;
    ctx->flank_timer_s = 3.0;
    ctx->last_damage_enemy_sid = -1;
    kn_rng_seed(&ctx->rng, 0x9E3779B97F4A7C15ULL);
    return ctx;
}

void kn_policy_ctx_destroy(kn_policy_ctx_t *ctx) {
    if (!ctx) return;
    kn_policy_ctx_shutdown(ctx);
    free(ctx);
}

static void kn_policy_ctx_full_reset(kn_policy_ctx_t *ctx);

int kn_policy_ctx_init(kn_policy_ctx_t *ctx, const char *weights_path) {
    if (!ctx || !weights_path || !*weights_path) return -1;
    if (ctx->ready) {
        kn_policy_ctx_full_reset(ctx);
        return 0;
    }
    if (g_core_refs == 0) {
        if (kr_bot_core_init() != KR_BOT_OK) return -1;
        if (kr_bot_core_set_profile(KR_BOT_PROFILE_KRUNKER_IO) != KR_BOT_OK) {
            kr_bot_core_shutdown();
            return -1;
        }
        if (kr_bot_core_load_krbot_file(weights_path) != KR_BOT_OK) {
            kr_bot_core_shutdown();
            return -1;
        }
        kn_policy_record_weights_meta(weights_path);
        /* Detect legacy pre-Wave-1 KRBOT1 models whose W1[:, 38..47] columns
         * were never trained (all near-zero) so we don't feed OOD tail obs.
         * KRBOT2 models and Wave-1-trained KRBOT1 models keep full o[0..47]. */
        g_legacy_zero_tail_obs = detect_legacy_tail_obs(weights_path);
        fprintf(stderr, "[kn_policy] loaded neural weights %s (sha256=%.16s, %lld B, legacy_tail=%d)\n",
                g_weights_path, g_weights_sha256, (long long)g_weights_size, g_legacy_zero_tail_obs);
        fflush(stderr);
    }
    g_core_refs++;
    kn_policy_ctx_full_reset(ctx);
    ctx->ready = 1;
    ctx->inferences = 0;
    return 0;
}

/*
 * Load the core on the first decision if the transport did not call
 * kn_policy_ctx_init itself. The weights path comes from KN_POLICY_WEIGHTS (or
 * KR_BOT_WEIGHTS), otherwise the canonical champion path is used.
 */
static int kn_policy_ctx_ensure_init(kn_policy_ctx_t *ctx) {
    if (ctx->ready) return 0;
    const char *w = getenv("KN_POLICY_WEIGHTS");
    if (!w || !*w) w = getenv("KR_BOT_WEIGHTS");
    if (!w || !*w) w = KN_POLICY_DEFAULT_WEIGHTS;
    if (kn_policy_ctx_init(ctx, w) != 0) return -1;
    return 0;
}

void kn_policy_ctx_shutdown(kn_policy_ctx_t *ctx) {
    if (!ctx) return;
    if (ctx->ready) {
        ctx->ready = 0;
        if (g_core_refs > 0) {
            g_core_refs--;
            if (g_core_refs == 0) {
                kr_bot_core_shutdown();
            }
        }
    }
    if (ctx->map_loaded) {
        kn_map_free(&ctx->map);
        ctx->map_loaded = 0;
    }
    ctx->shared_map = NULL;
    ctx->loaded_map_index = -1;
    ctx->peer_count = 0;
    ctx->self_sid = -1;
    ctx->want_valid = 0;
}

int kn_policy_ctx_set_map_index(kn_policy_ctx_t *ctx, int map_index) {
    if (!ctx || map_index < 0 || map_index > 99) return -1;
    if ((ctx->map_loaded || ctx->shared_map) && ctx->loaded_map_index == map_index) return 0;

    const char *env_dir = getenv("KN_MAP_DIR");
    const char *candidates[4] = {
        (env_dir && *env_dir) ? env_dir : NULL,
        "/var/lib/krunkbots/maps",
        "/opt/krunknative-svc/current/assets/maps/official",
        KN_MAP_DEFAULT_DIR,
    };

    char prefix[8];
    snprintf(prefix, sizeof(prefix), "%02d_", map_index);

    char found_path[1024];
    found_path[0] = '\0';
    for (int ci = 0; ci < 4 && !found_path[0]; ci++) {
        const char *dir_path = candidates[ci];
        if (!dir_path || !*dir_path) continue;
        DIR *d = opendir(dir_path);
        if (!d) continue;
        struct dirent *ent;
        while ((ent = readdir(d)) != NULL) {
            size_t nlen = strlen(ent->d_name);
            if (nlen > 8 && strncmp(ent->d_name, prefix, 3) == 0 &&
                strcmp(ent->d_name + nlen - 5, ".json") == 0) {
                snprintf(found_path, sizeof(found_path), "%s/%s", dir_path, ent->d_name);
                break;
            }
        }
        closedir(d);
    }

    if (!found_path[0]) {
        fprintf(stderr, "[kn_policy] map_loaded=0 index=%d reason=not_found\n", map_index);
        fflush(stderr);
        return -1;
    }

    kn_map_t next;
    memset(&next, 0, sizeof(next));
    if (kn_map_load(found_path, &next) != 0) {
        fprintf(stderr, "[kn_policy] map_loaded=0 index=%d path=%s reason=load_failed\n",
                map_index, found_path);
        fflush(stderr);
        return -1;
    }
    int nav_nodes = kn_map_nav_build(&next);

    if (ctx->map_loaded) kn_map_free(&ctx->map);
    ctx->shared_map = NULL;
    ctx->map = next;
    ctx->map_loaded = 1;
    ctx->loaded_map_index = map_index;
    ctx->nav_path_len = 0;
    ctx->nav_path_idx = 0;
    ctx->nav_goal_cached = 0;
    ctx->patrol_valid = 0;
    ctx->nav_repath_s = 0.0;
    fprintf(stderr, "[kn_policy] map_loaded=1 index=%d path=%s boxes=%d nav_nodes=%d\n",
            map_index, found_path, ctx->map.count, nav_nodes);
    fflush(stderr);
    return 0;
}

void kn_policy_ctx_set_shared_map(kn_policy_ctx_t *ctx, const kn_map_t *map, int map_index) {
    if (!ctx) return;
    if (ctx->map_loaded) {
        kn_map_free(&ctx->map);
        ctx->map_loaded = 0;
    }
    ctx->shared_map = map;
    ctx->loaded_map_index = map ? map_index : -1;
}

int kn_policy_ctx_map_box_count(const kn_policy_ctx_t *ctx) {
    if (!ctx) return 0;
    const kn_map_t *m = ctx_active_map(ctx);
    return m ? m->count : 0;
}

int kn_policy_ctx_ready(const kn_policy_ctx_t *ctx) { return ctx ? ctx->ready : 0; }

static void kn_policy_ctx_full_reset(kn_policy_ctx_t *ctx) {
    if (!ctx) return;
    memset(ctx->peers, 0, sizeof(ctx->peers));
    ctx->peer_count = 0;
    ctx->want_valid = 0;
    ctx->yaw_vel = 0.0;
    ctx->pitch_vel = 0.0;
    ctx->yaw_acc = 0.0;
    ctx->pitch_acc = 0.0;
    ctx->locked_target_sid = -1;
    ctx->locked_target_lost_s = 0.0;
    ctx->clear_active = 0;
    ctx->clear_move_dir = 0;
    ctx->clear_timer_s = 0.0;
    ctx->clear_sign = 1;
    /* A new round starts with no target and a fresh reaction timer. */
    memset(&ctx->react, 0, sizeof(ctx->react));
    ctx->react.last_target_id = -1;
    ctx->target_sid = -1;
    /* Re-seed the delay RNG so a round never inherits the previous draw state. */
    kn_rng_seed(&ctx->rng, 0x9E3779B97F4A7C15ULL);
    ctx->air_time = 0.0;
    ctx->ground_time = 0.0;
    ctx->prev_on_ground = 1;
    ctx->prev_on_ground_valid = 0;
    ctx->bhop_chain = 0.0f;
    ctx->strafe_phase = 0.0;
    ctx->last_pos[0] = ctx->last_pos[1] = ctx->last_pos[2] = 0.0;
    ctx->last_pos_valid = 0;
    ctx->stuck_s = 0.0;
    ctx->stuck_window_s = 0.0;
    ctx->stuck_anchor[0] = ctx->stuck_anchor[1] = ctx->stuck_anchor[2] = 0.0;
    ctx->stuck_anchor_valid = 0;
    ctx->escape_pos[0] = ctx->escape_pos[1] = ctx->escape_pos[2] = 0.0;
    ctx->escape_timer_s = 0.0;
    ctx->last_jump = 0;
    ctx->last_crouch = 0;
    ctx->last_ads = 0;
    ctx->ads_target_sid = -1;
    ctx->last_ads_reason = "init";
    ctx->ads_ticks_total = 0;
    ctx->ads_on_ticks = 0;
    ctx->ads_blk_no_target = 0;
    ctx->ads_blk_no_los = 0;
    ctx->ads_blk_weapon = 0;
    ctx->ads_blk_reload = 0;
    ctx->ads_blk_close = 0;
    ctx->ads_blk_far = 0;
    ctx->ads_blk_angle = 0;
    ctx->ads_blk_move = 0;
    ctx->semi_fire_timer_s = 0.0;
    ctx->did_jump = 0;
    ctx->los_cache_sid = -1;
    ctx->los_cache_valid = 0;
    ctx->los_cache_visible = 0;
    ctx->los_cache_self_pos[0] = ctx->los_cache_self_pos[1] = ctx->los_cache_self_pos[2] = 0.0;
    ctx->los_cache_self_crouch = 0;
    ctx->los_cache_enemy_pos[0] = ctx->los_cache_enemy_pos[1] = ctx->los_cache_enemy_pos[2] = 0.0;
    ctx->los_cache_enemy_crouch = 0;
    ctx->los_cache_enemy_aim_frac = 0.0;
    ctx->last_reacted = 0;
    ctx->prev_self_hp = 100.0;
    ctx->prev_self_hp_valid = 0;
    ctx->last_damaged_from[0] = ctx->last_damaged_from[1] = ctx->last_damaged_from[2] = 0.0;
    ctx->has_damaged_from = 0;
    ctx->damage_memory_s = 0.0;
    ctx->last_seen_enemy_pos[0] = ctx->last_seen_enemy_pos[1] = ctx->last_seen_enemy_pos[2] = 0.0;
    ctx->has_last_seen_enemy = 0;
    ctx->last_seen_age_s = 0.0;
    ctx->goal_pos[0] = ctx->goal_pos[1] = ctx->goal_pos[2] = 0.0;
    ctx->goal_valid = 0;
    ctx->next_turn_angle = 0.0f;
    ctx->nav_path_len = 0;
    ctx->nav_path_idx = 0;
    ctx->nav_goal_cached = 0;
    ctx->nav_repath_s = 0.0;
    ctx->patrol_valid = 0;
    ctx->patrol_age_s = 0.0;
    ctx->patrol_seed = (uint32_t)(ctx->self_sid * 2654435761u + 0x1337u);
    ctx->pen_count = 0;
    memset(ctx->pen_ttl, 0, sizeof(ctx->pen_ttl));
    ctx->nav_stuck_window_s = 0.0;
    ctx->nav_stuck_anchor_valid = 0;
    ctx->nav_escape_s = 0.0;
    ctx->nav_escape_yaw = 0.0;
    ctx->prev_look_yaw = 0.0;
    ctx->nav_prev_wp[0] = ctx->nav_prev_wp[1] = ctx->nav_prev_wp[2] = 0.0;
    ctx->nav_prev_wp_valid = 0;
    ctx->low_spd_s = 0.0;
    kn_squad_board_reset(&ctx->owned_squad, 0);
    memset(&ctx->last_squad_dec, 0, sizeof(ctx->last_squad_dec));
    ctx->last_squad_dec.focus_sid = -1;
    ctx->last_squad_dec.trade_target_sid = -1;
    ctx->last_squad_dec.zero_wallhack_active = 1;
    ctx->flank_side = (ctx->self_sid & 1) ? 1.0 : -1.0;
    ctx->flank_timer_s = 3.0;
    ctx->last_damage_enemy_sid = -1;
}

/* Refresh only the peer table (preserving reaction timer, camera velocity,
 * lock hysteresis, ADS counters, and A* nav path across per-tick snapshot
 * callers such as kn_arena_bench). Full round resets use kn_policy_ctx_init. */
void kn_policy_ctx_reset_peers(kn_policy_ctx_t *ctx) {
    if (!ctx) return;
    memset(ctx->peers, 0, sizeof(ctx->peers));
    ctx->peer_count = 0;
    ctx->los_cache_valid = 0;
}

int kn_policy_ctx_update_peer(kn_policy_ctx_t *ctx, const kn_policy_peer_t *peer) {
    if (!ctx || !peer) return -1;
    kn_policy_peer_t *p = peer_by_sid(ctx, peer->sid);
    if (!p) {
        if (ctx->peer_count >= KN_POLICY_MAX_PEERS) return -1;
        p = &ctx->peers[ctx->peer_count++];
        memset(p, 0, sizeof(*p));
        p->sid = peer->sid;
        p->max_hp = 100.0;
        p->hp = 100.0;
    }
    if (peer->socket_id[0]) {
        memcpy(p->socket_id, peer->socket_id, sizeof(p->socket_id));
        p->socket_id[sizeof(p->socket_id) - 1] = '\0';
    }
    if (peer->max_hp > 0.0) p->max_hp = peer->max_hp;
    if (isfinite(peer->hp) && peer->hp > p->max_hp) p->max_hp = peer->hp;
    p->x = peer->x;
    p->y = peer->y;
    p->z = peer->z;
    p->vx = peer->vx;
    p->vy = peer->vy;
    p->vz = peer->vz;
    p->yaw = peer->yaw;
    p->pitch = peer->pitch;
    p->hp = isfinite(peer->hp) ? peer->hp : p->hp;
    p->weapon = peer->weapon;
    p->on_ground = peer->on_ground;
    p->crouching = peer->crouching;
    p->alive = (peer->alive && p->hp > 0.0) ? 1 : 0;
    p->is_self = peer->is_self;
    p->seen = 1;
    p->team = peer->team;
    return 0;
}

void kn_policy_ctx_set_self_sid(kn_policy_ctx_t *ctx, int32_t sid) {
    if (ctx) ctx->self_sid = sid;
}
int32_t kn_policy_ctx_self_sid(const kn_policy_ctx_t *ctx) { return ctx ? ctx->self_sid : -1; }
int kn_policy_ctx_last_jump(const kn_policy_ctx_t *ctx) { return ctx ? ctx->last_jump : 0; }
int kn_policy_ctx_last_crouch(const kn_policy_ctx_t *ctx) { return ctx ? ctx->last_crouch : 0; }
int kn_policy_ctx_last_ads(const kn_policy_ctx_t *ctx) { return ctx ? ctx->last_ads : 0; }
const char *kn_policy_ctx_last_ads_reason(const kn_policy_ctx_t *ctx) {
    return (ctx && ctx->last_ads_reason) ? ctx->last_ads_reason : "none";
}
uint64_t kn_policy_ctx_inference_count(const kn_policy_ctx_t *ctx) {
    return ctx ? ctx->inferences : 0;
}

/* Backward-compatible wrappers over g_default_ctx. */
int kn_policy_init(const char *weights_path) {
    return kn_policy_ctx_init(&g_default_ctx, weights_path);
}
void kn_policy_shutdown(void) { kn_policy_ctx_shutdown(&g_default_ctx); }
int kn_policy_ready(void) { return kn_policy_ctx_ready(&g_default_ctx); }
void kn_policy_reset_peers(void) { kn_policy_ctx_reset_peers(&g_default_ctx); }
int kn_policy_update_peer(const kn_policy_peer_t *peer) {
    return kn_policy_ctx_update_peer(&g_default_ctx, peer);
}
void kn_policy_set_self_sid(int32_t sid) { kn_policy_ctx_set_self_sid(&g_default_ctx, sid); }
int32_t kn_policy_self_sid(void) { return kn_policy_ctx_self_sid(&g_default_ctx); }
int kn_policy_set_map_index(int map_index) {
    return kn_policy_ctx_set_map_index(&g_default_ctx, map_index);
}
int kn_policy_map_box_count(void) { return kn_policy_ctx_map_box_count(&g_default_ctx); }

/* Physics-aware dead-reckoning step against the loaded official map colliders.
 * Matches kr-server/src/sim.rs (PLAYER_RADIUS=2.45, PLAYER_HEIGHT=11.0,
 * CLIMB_HEIGHT=3.0, GRAVITY=180.0). Prevents dead-reckoning from ever clipping
 * self->pos through walls or sinking through floors underground. */
static int map_horizontally_blocked(const kn_map_t *map, double x, double y, double z) {
    const double r = 2.45;
    const double climb_h = 3.0;
    const double body_h = 11.0;
    const double y_lo = y + climb_h;
    const double y_hi = y + body_h;
    for (int i = 0; i < map->count; i++) {
        const kn_map_box_t *b = &map->boxes[i];
        if (b->max_y <= y_lo + 1e-4 || b->min_y >= y_hi - 1e-4) continue;
        if (!kn_nav_box_overlaps_xz(b, x - r, x + r, z - r, z + r)) continue;
        return 1;
    }
    return 0;
}

static void kn_policy_step_dead_reckon_sub(const kn_map_t *map, double *x, double *y, double *z,
                                           double *vx, double *vy, double *vz, int *on_ground,
                                           double dt_s) {
    const double r = 2.45;
    const double body_h = 11.0;
    const double climb_h = 3.0;
    const double gravity = 180.0;

    /* Axis-separated horizontal move with AABB + knee & chest raycast stop. */
    if (fabs(*vx) > 0.05) {
        double dx = (*vx) * dt_s;
        double nx = *x + dx;
        double orig_k[3] = {*x, *y + 3.5, *z};
        double orig_c[3] = {*x, *y + 7.5, *z};
        double dir[3] = {dx > 0.0 ? 1.0 : -1.0, 0.0, 0.0};
        double need = fabs(dx) + r;
        double hit_k = kn_map_ray_distance(map, orig_k, dir, need);
        double hit_c = kn_map_ray_distance(map, orig_c, dir, need);
        double hit_d = (hit_k < hit_c) ? hit_k : hit_c;
        if (hit_d + 1e-3 < need || map_horizontally_blocked(map, nx, *y, *z)) {
            *vx = 0.0;
        } else {
            *x = nx;
        }
    }
    if (fabs(*vz) > 0.05) {
        double dz = (*vz) * dt_s;
        double nz = *z + dz;
        double orig_k[3] = {*x, *y + 3.5, *z};
        double orig_c[3] = {*x, *y + 7.5, *z};
        double dir[3] = {0.0, 0.0, dz > 0.0 ? 1.0 : -1.0};
        double need = fabs(dz) + r;
        double hit_k = kn_map_ray_distance(map, orig_k, dir, need);
        double hit_c = kn_map_ray_distance(map, orig_c, dir, need);
        double hit_d = (hit_k < hit_c) ? hit_k : hit_c;
        if (hit_d + 1e-3 < need || map_horizontally_blocked(map, *x, *y, nz)) {
            *vz = 0.0;
        } else {
            *z = nz;
        }
    }

    /* Vertical integration with Krunker gravity, floor support clamp, and ceiling clamp. */
    double reach = (*on_ground) ? climb_h : 0.5;
    double max_top = *y + reach;
    int have_support = 0;
    double support_top = -1e9;
    for (int i = 0; i < map->count; i++) {
        const kn_map_box_t *b = &map->boxes[i];
        if (b->max_y > max_top + 1e-4) continue;
        if (!kn_nav_box_overlaps_xz(b, *x - r, *x + r, *z - r, *z + r)) continue;
        if (!have_support || b->max_y > support_top) {
            support_top = b->max_y;
            have_support = 1;
        }
    }

    if (!(*on_ground)) {
        *vy -= gravity * dt_s;
        if (*vy < -120.0) *vy = -120.0;
    } else {
        *vy = 0.0;
    }

    double ny = *y + (*vy) * dt_s;
    if (have_support && ny <= support_top + 1e-4 && (*on_ground || *vy <= 0.0)) {
        *y = support_top;
        *vy = 0.0;
        *on_ground = 1;
    } else if (!have_support && ny < *y) {
        /* No floor collider directly under footprint: keep falling while above
         * y = 0.0 so bots never freeze midair, and clamp at 0.0 on touchdown. */
        if (*y >= 0.0 && ny < 0.0) {
            *y = 0.0;
            *vy = 0.0;
            *on_ground = 1;
        } else if (*y > 0.0) {
            *y = ny;
            *on_ground = 0;
        } else {
            *vy = 0.0;
        }
    } else {
        if (*vy > 0.0) {
            double head_now = *y + body_h;
            double head_next = ny + body_h;
            for (int i = 0; i < map->count; i++) {
                const kn_map_box_t *b = &map->boxes[i];
                if (!kn_nav_box_overlaps_xz(b, *x - r, *x + r, *z - r, *z + r)) continue;
                if (b->min_y >= head_now - 1e-4 && b->min_y <= head_next) {
                    ny = b->min_y - body_h;
                    *vy = 0.0;
                    head_next = ny + body_h;
                }
            }
        }
        *y = ny;
        *on_ground = 0;
    }
}

void kn_policy_step_dead_reckon(double *x, double *y, double *z, double *vx, double *vy,
                                double *vz, int *on_ground, double dt_s) {
    if (!x || !y || !z || !vx || !vy || !vz || !on_ground) return;
    if (!(dt_s > 0.0)) return;
    const kn_map_t *map = ctx_active_map(&g_default_ctx);
    if (!map || map->count <= 0) return;

    double remaining = (dt_s > 0.4) ? 0.4 : dt_s;
    int steps = (int)ceil(remaining / 0.05);
    if (steps < 1) steps = 1;
    if (steps > 8) steps = 8;
    double sub_dt = remaining / (double)steps;
    for (int s = 0; s < steps; s++) {
        kn_policy_step_dead_reckon_sub(map, x, y, z, vx, vy, vz, on_ground, sub_dt);
    }
}

/* 60Hz client-side movement prediction between authoritative server "l" packets
 * (which arrive ~once every 700-900ms at high ping). Accelerates along move_dir
 * relative to yaw using Krunker's forward vector (-sin(yaw), -cos(yaw)), applies
 * jump impulse when grounded, then delegates collision/gravity to dead_reckon. */
void kn_policy_step_client_pred(double *x, double *y, double *z, double *vx, double *vy,
                                double *vz, int *on_ground, double yaw, int move_dir, int jump,
                                int crouch, double dt_s) {
    if (!x || !y || !z || !vx || !vy || !vz || !on_ground) return;
    if (!(dt_s > 0.0)) return;

    double remaining = (dt_s > 0.4) ? 0.4 : dt_s;
    int steps = (int)ceil(remaining / 0.05);
    if (steps < 1) steps = 1;
    if (steps > 8) steps = 8;
    double sub_dt = remaining / (double)steps;

    const double max_spd = crouch ? 18.0 : 35.0;
    for (int s = 0; s < steps; s++) {
        const double accel = (*on_ground) ? 10.0 : 3.5;
        const double decel = (*on_ground) ? 8.5 : 0.8;

        if (move_dir >= 0 && move_dir <= 7) {
            const double ang = (double)move_dir * (3.14159265358979323846 * 0.25);
            const double move_yaw = yaw - ang;
            const double tx = -sin(move_yaw) * max_spd;
            const double tz = -cos(move_yaw) * max_spd;
            const double alpha = (accel * sub_dt > 1.0) ? 1.0 : (accel * sub_dt);
            *vx += (tx - *vx) * alpha;
            *vz += (tz - *vz) * alpha;
        } else {
            const double damp = (decel * sub_dt > 1.0) ? 0.0 : (1.0 - decel * sub_dt);
            *vx *= damp;
            *vz *= damp;
        }

        if (jump && *on_ground && s == 0) {
            *vy = 62.0;
            *on_ground = 0;
        }

        kn_policy_step_dead_reckon(x, y, z, vx, vy, vz, on_ground, sub_dt);
    }
}
int kn_policy_last_jump(void) { return kn_policy_ctx_last_jump(&g_default_ctx); }
int kn_policy_last_crouch(void) { return kn_policy_ctx_last_crouch(&g_default_ctx); }
int kn_policy_last_ads(void) { return kn_policy_ctx_last_ads(&g_default_ctx); }
uint64_t kn_policy_inference_count(void) { return kr_bot_core_inference_count(); }

/* ------------------------------------------------------------------ */
/* The reaction latency gate (kr-bots/src/humanize.rs)                   */
/* ------------------------------------------------------------------ */

/*
 * Draw one reaction delay in seconds:
 *   delay = clamp(base_s + exp(log_mu + log_sigma * Z), min_s, max_s)
 * with Z from a Box-Muller transform. Mirrors
 * kr-bots/src/humanize.rs ReactionLatencyConfig::sample_delay_s.
 */
static double kn_react_sample_delay(kn_policy_ctx_t *ctx) {
    double u1 = kn_rng_next_f64(&ctx->rng);
    double u2 = kn_rng_next_f64(&ctx->rng);
    if (u1 < 1e-7) u1 = 1e-7;
    double z = sqrt(-2.0 * log(u1)) * cos(6.28318530717958647692 * u2);
    if (z < -3.0) z = -3.0;
    if (z > 3.0) z = 3.0;
    double exponent = KN_REACT_LOG_MU + KN_REACT_LOG_SIGMA * z;
    if (exponent < -6.0) exponent = -6.0;
    if (exponent > 2.0) exponent = 2.0;
    double delay = (double)KN_REACT_BASE_S + exp(exponent);
    if (delay < (double)KN_REACT_MIN_S) delay = (double)KN_REACT_MIN_S;
    if (delay > (double)KN_REACT_MAX_S) delay = (double)KN_REACT_MAX_S;
    return delay;
}

/*
 * Advance the reaction timer. Returns 1 only once the bot has reacted to the
 * current target. Mirrors ReactionLatencyState::update.
 */
static int kn_react_update(kn_policy_ctx_t *ctx, int has_los_target, int32_t target_id, double dt) {
    if (dt < 0.0) dt = 0.0;
    if (dt > 0.1) dt = 0.1;

    if (!has_los_target) {
        if (ctx->react.active_has_target) {
            ctx->react.lost_target_elapsed_s += dt;
            if (ctx->react.lost_target_elapsed_s > 10.0) ctx->react.lost_target_elapsed_s = 10.0;
            if (ctx->react.lost_target_elapsed_s > (double)KN_REACT_GRACE_S) {
                ctx->react.active_has_target = 0;
                ctx->react.last_target_id = -1;
                ctx->react.reaction_remaining_s = 0.0;
            }
        }
        return 0;
    }

    int switched = (ctx->react.last_target_id >= 0 && target_id >= 0 &&
                    ctx->react.last_target_id != target_id);
    if (!ctx->react.active_has_target || switched) {
        double delay = kn_react_sample_delay(ctx);
        ctx->react.reaction_remaining_s = delay;
        ctx->react.last_drawn_delay_s = delay;
        ctx->react.draws++;
        ctx->react.active_has_target = 1;
        ctx->react.last_target_id = target_id;
        ctx->react.lost_target_elapsed_s = 0.0;
        return ctx->react.reaction_remaining_s <= 0.0;
    }

    ctx->react.lost_target_elapsed_s = 0.0;
    if (target_id >= 0) ctx->react.last_target_id = target_id;
    ctx->react.reaction_remaining_s -= dt;
    if (ctx->react.reaction_remaining_s < 0.0) ctx->react.reaction_remaining_s = 0.0;
    return ctx->react.reaction_remaining_s <= 0.0;
}

static inline kn_squad_blackboard_t *ctx_active_squad(kn_policy_ctx_t *ctx) {
    if (!ctx) return NULL;
    return ctx->shared_squad ? ctx->shared_squad : &ctx->owned_squad;
}

static inline const kn_squad_blackboard_t *ctx_active_squad_const(const kn_policy_ctx_t *ctx) {
    if (!ctx) return NULL;
    return ctx->shared_squad ? ctx->shared_squad : &ctx->owned_squad;
}

const char *kn_squad_role_name(kn_squad_role_t role) {
    switch (role) {
        case KN_SQUAD_ROLE_POINT: return "Point";
        case KN_SQUAD_ROLE_SUPPORT: return "Support";
        case KN_SQUAD_ROLE_FLANKER: return "Flanker";
        case KN_SQUAD_ROLE_OBJECTIVE: return "ObjectiveHolder";
        case KN_SQUAD_ROLE_LURKER: return "Lurker";
    }
    return "Point";
}

const char *kn_squad_behaviour_name(kn_squad_behaviour_t beh) {
    switch (beh) {
        case KN_BEH_NONE: return "None";
        case KN_BEH_TRADE_ON_CONTACT: return "TradeOnContact";
        case KN_BEH_ROTATE_ON_CALLOUT: return "RotateOnCallout";
        case KN_BEH_HOLD_ANGLE: return "HoldAngle";
        case KN_BEH_AVOID_OVEREXTEND: return "AvoidOverextend";
        case KN_BEH_BREAK_PUSH: return "BreakPushUtility";
        case KN_BEH_RETREAT_OUTNUMBERED: return "RetreatWhenOutnumbered";
    }
    return "None";
}

void kn_squad_board_reset(kn_squad_blackboard_t *bb, int32_t team) {
    if (!bb) return;
    memset(bb, 0, sizeof(*bb));
    bb->team = team;
    bb->focus_sid = -1;
    bb->obj_holder_sid = -1;
    for (int i = 0; i < KN_SQUAD_MAX_CALLOUTS; i++) {
        bb->callouts[i].enemy_sid = -1;
        bb->callouts[i].spotter_sid = -1;
    }
    for (int i = 0; i < KN_SQUAD_MAX_LOCKS; i++) {
        bb->locks[i].owner_sid = -1;
        bb->locks[i].target_sid = -1;
    }
}

static kn_squad_callout_t *sq_callout_mut(kn_squad_blackboard_t *bb, int32_t enemy_sid) {
    if (!bb || enemy_sid < 0) return NULL;
    for (int i = 0; i < bb->callout_count; i++) {
        if (bb->callouts[i].enemy_sid == enemy_sid) return &bb->callouts[i];
    }
    return NULL;
}

const kn_squad_callout_t *kn_squad_board_find_callout(const kn_squad_blackboard_t *bb,
                                                      int32_t enemy_sid) {
    if (!bb || enemy_sid < 0) return NULL;
    for (int i = 0; i < bb->callout_count; i++) {
        if (bb->callouts[i].enemy_sid == enemy_sid) return &bb->callouts[i];
    }
    return NULL;
}

int kn_squad_board_has_fresh_callout(const kn_squad_blackboard_t *bb,
                                     int32_t enemy_sid, double max_age_s) {
    const kn_squad_callout_t *c = kn_squad_board_find_callout(bb, enemy_sid);
    return (c && c->age_s <= max_age_s) ? 1 : 0;
}

int kn_squad_board_post_callout(kn_squad_blackboard_t *bb, int32_t spotter_sid,
                                int32_t enemy_sid, const double pos[3],
                                const double vel[3], double hp, double max_hp,
                                int has_los, int from_damage) {
    /* Strict zero-wallhack invariant: refuse unperceived enemy reports. */
    if (!bb || enemy_sid < 0 || !pos || (!has_los && !from_damage)) return -1;

    kn_squad_callout_t *c = sq_callout_mut(bb, enemy_sid);
    if (!c) {
        if (bb->callout_count < KN_SQUAD_MAX_CALLOUTS) {
            c = &bb->callouts[bb->callout_count++];
        } else {
            /* Evict stalest entry. */
            int oldest = 0;
            for (int i = 1; i < bb->callout_count; i++) {
                if (bb->callouts[i].age_s > bb->callouts[oldest].age_s) oldest = i;
            }
            c = &bb->callouts[oldest];
        }
        memset(c, 0, sizeof(*c));
        c->enemy_sid = enemy_sid;
        c->spotter_sid = spotter_sid;
    }

    c->pos[0] = pos[0];
    c->pos[1] = pos[1];
    c->pos[2] = pos[2];
    if (vel) {
        c->vel[0] = vel[0];
        c->vel[1] = vel[1];
        c->vel[2] = vel[2];
    }
    if (hp >= 0.0) c->hp = hp;
    c->max_hp = (max_hp > 0.0) ? max_hp : 100.0;
    c->age_s = 0.0;
    c->visible_now = has_los ? 1 : c->visible_now;
    c->from_damage = from_damage ? 1 : c->from_damage;
    if (has_los) {
        if (c->spotter_sid != spotter_sid) c->spotter_count++;
        else if (c->spotter_count < 1) c->spotter_count = 1;
    }
    if (c->spotter_sid < 0) c->spotter_sid = spotter_sid;
    return 0;
}

void kn_squad_board_release_locks_by(kn_squad_blackboard_t *bb, int32_t owner_sid) {
    if (!bb || owner_sid < 0) return;
    int w = 0;
    for (int i = 0; i < bb->lock_count; i++) {
        if (bb->locks[i].owner_sid == owner_sid || bb->locks[i].target_sid == owner_sid) continue;
        if (w != i) bb->locks[w] = bb->locks[i];
        w++;
    }
    bb->lock_count = w;
}

int kn_squad_board_is_locked_by_other(const kn_squad_blackboard_t *bb,
                                      int32_t owner_sid, int32_t target_sid) {
    if (!bb || target_sid < 0) return 0;
    if (bb->focus_sid == target_sid) return 0; /* Focus target is shared for focus fire. */
    for (int i = 0; i < bb->lock_count; i++) {
        const kn_squad_angle_lock_t *lk = &bb->locks[i];
        if (lk->target_sid == target_sid && lk->owner_sid != owner_sid && lk->ttl_s > 0.0) {
            return 1;
        }
    }
    return 0;
}

int kn_squad_board_try_lock_angle(kn_squad_blackboard_t *bb, int32_t owner_sid,
                                  int32_t target_sid, const double anchor_pos[3],
                                  double yaw) {
    if (!bb || owner_sid < 0) return 0;
    for (int i = 0; i < bb->lock_count; i++) {
        kn_squad_angle_lock_t *lk = &bb->locks[i];
        if (target_sid >= 0 && lk->target_sid == target_sid) {
            if (lk->owner_sid == owner_sid || lk->ttl_s <= 0.0) {
                lk->owner_sid = owner_sid;
                if (anchor_pos) {
                    lk->anchor_pos[0] = anchor_pos[0];
                    lk->anchor_pos[1] = anchor_pos[1];
                    lk->anchor_pos[2] = anchor_pos[2];
                }
                lk->yaw = yaw;
                lk->ttl_s = KN_SQUAD_LOCK_TTL_S;
                return 1;
            }
            return 0;
        }
    }
    if (bb->lock_count >= KN_SQUAD_MAX_LOCKS) return 0;
    kn_squad_angle_lock_t *lk = &bb->locks[bb->lock_count++];
    lk->owner_sid = owner_sid;
    lk->target_sid = target_sid;
    if (anchor_pos) {
        lk->anchor_pos[0] = anchor_pos[0];
        lk->anchor_pos[1] = anchor_pos[1];
        lk->anchor_pos[2] = anchor_pos[2];
    } else {
        lk->anchor_pos[0] = lk->anchor_pos[1] = lk->anchor_pos[2] = 0.0;
    }
    lk->yaw = yaw;
    lk->ttl_s = KN_SQUAD_LOCK_TTL_S;
    return 1;
}

int kn_squad_board_set_objective(kn_squad_blackboard_t *bb, int active,
                                 const double obj_pos[3], int32_t holder_sid) {
    if (!bb) return -1;
    bb->obj_active = active ? 1 : 0;
    bb->obj_holder_sid = holder_sid;
    if (active && obj_pos) {
        bb->obj_pos[0] = obj_pos[0];
        bb->obj_pos[1] = obj_pos[1];
        bb->obj_pos[2] = obj_pos[2];
    }
    return 0;
}

void kn_squad_board_on_death(kn_squad_blackboard_t *bb, int32_t victim_sid,
                             int32_t killer_sid, const double killer_pos[3],
                             int same_team_victim) {
    if (!bb || victim_sid < 0) return;
    kn_squad_board_release_locks_by(bb, victim_sid);
    if (same_team_victim && killer_sid >= 0 && killer_sid != victim_sid && killer_pos) {
        if (bb->trade_count < KN_SQUAD_MAX_KILLS) {
            kn_squad_trade_t *tr = &bb->trades[bb->trade_count++];
            tr->victim_sid = victim_sid;
            tr->killer_sid = killer_sid;
            tr->killer_pos[0] = killer_pos[0];
            tr->killer_pos[1] = killer_pos[1];
            tr->killer_pos[2] = killer_pos[2];
            tr->age_s = 0.0;
            tr->traded = 0;
        }
        /* Post real damage/kill callout so Support can TradeOnContact. */
        kn_squad_board_post_callout(bb, victim_sid, killer_sid, killer_pos,
                                    NULL, -1.0, 100.0, 0, 1);
    } else if (!same_team_victim) {
        /* Enemy died: mark any matching pending trade as traded. */
        for (int i = bb->trade_count - 1; i >= 0; i--) {
            kn_squad_trade_t *tr = &bb->trades[i];
            if (!tr->traded && tr->killer_sid == victim_sid &&
                tr->age_s <= KN_SQUAD_TRADE_WINDOW_S) {
                tr->traded = 1;
                break;
            }
        }
        /* Drop callout for dead enemy. */
        int w = 0;
        for (int i = 0; i < bb->callout_count; i++) {
            if (bb->callouts[i].enemy_sid == victim_sid) continue;
            if (w != i) bb->callouts[w] = bb->callouts[i];
            w++;
        }
        bb->callout_count = w;
        if (bb->focus_sid == victim_sid) bb->focus_sid = -1;
    }
}

void kn_squad_board_tick(kn_squad_blackboard_t *bb, double dt_s) {
    if (!bb) return;
    if (!(dt_s > 0.0) || dt_s > 0.5) dt_s = 0.05;

    int cw = 0;
    int fresh_n = 0;
    for (int i = 0; i < bb->callout_count; i++) {
        kn_squad_callout_t *c = &bb->callouts[i];
        c->age_s += dt_s;
        if (c->age_s > 0.15) {
            c->visible_now = 0;
            c->spotter_count = 0;
        }
        if (c->age_s > KN_SQUAD_MEMORY_S) continue;
        if (c->age_s <= KN_SQUAD_CALLOUT_FRESH_S) fresh_n++;
        if (cw != i) bb->callouts[cw] = *c;
        cw++;
    }
    bb->callout_count = cw;
    bb->known_enemy_count = fresh_n;

    /* Detect coordinated enemy push (2+ fresh callouts within 185u). */
    bb->push_detected = 0;
    for (int i = 0; i < bb->callout_count && !bb->push_detected; i++) {
        if (bb->callouts[i].age_s > KN_SQUAD_FOCUS_FRESH_S) continue;
        for (int j = i + 1; j < bb->callout_count; j++) {
            if (bb->callouts[j].age_s > KN_SQUAD_FOCUS_FRESH_S) continue;
            double d = hypot(bb->callouts[i].pos[0] - bb->callouts[j].pos[0],
                             bb->callouts[i].pos[2] - bb->callouts[j].pos[2]);
            if (d <= 185.0) {
                bb->push_detected = 1;
                break;
            }
        }
    }

    int tw = 0;
    for (int i = 0; i < bb->trade_count; i++) {
        kn_squad_trade_t *tr = &bb->trades[i];
        tr->age_s += dt_s;
        if (tr->age_s > KN_SQUAD_TRADE_WINDOW_S) continue;
        if (tw != i) bb->trades[tw] = *tr;
        tw++;
    }
    bb->trade_count = tw;

    int lw = 0;
    for (int i = 0; i < bb->lock_count; i++) {
        kn_squad_angle_lock_t *lk = &bb->locks[i];
        lk->ttl_s -= dt_s;
        if (lk->ttl_s <= 0.0) continue;
        if (lw != i) bb->locks[lw] = *lk;
        lw++;
    }
    bb->lock_count = lw;

    if (bb->rotate.active) {
        bb->rotate.age_s += dt_s;
        if (bb->rotate.age_s > KN_SQUAD_CALLOUT_FRESH_S) {
            bb->rotate.active = 0;
            bb->rotate.priority = 0;
        }
    }

    /* Focus-fire target selection: low HP + multi-spotter + vis + obj proximity + hysteresis. */
    int32_t prev_focus = bb->focus_sid;
    int32_t best_sid = -1;
    double best_score = -1e30;
    for (int i = 0; i < bb->callout_count; i++) {
        const kn_squad_callout_t *c = &bb->callouts[i];
        if (c->age_s > KN_SQUAD_FOCUS_FRESH_S) continue;
        double max_hp = (c->max_hp > 1.0) ? c->max_hp : 100.0;
        double hp_frac = clamp_d(c->hp / max_hp, 0.0, 1.0);
        double low_hp = (1.0 - hp_frac) * 3.5;
        double spotters = (double)c->spotter_count * 1.5;
        double vis = c->visible_now ? 2.0 : 0.0;
        double obj_b = (bb->obj_active &&
                        hypot(c->pos[0] - bb->obj_pos[0], c->pos[2] - bb->obj_pos[2]) <= 110.0)
                           ? 2.0
                           : 0.0;
        double prox = 150.0 / (hypot(c->pos[0] - bb->centroid[0],
                                     c->pos[2] - bb->centroid[2]) + 40.0);
        double hyst = (c->enemy_sid == prev_focus) ? 0.75 : 0.0;
        double sc = low_hp + spotters + vis + obj_b + prox + hyst;
        if (sc > best_score) {
            best_score = sc;
            best_sid = c->enemy_sid;
        }
    }
    bb->focus_sid = best_sid;
}

static kn_squad_role_t kn_squad_assign_role(const kn_policy_ctx_t *ctx,
                                            const kn_policy_peer_t *self,
                                            kn_squad_blackboard_t *bb) {
    if (!ctx || !self || !bb) return KN_SQUAD_ROLE_POINT;
    int32_t ally_sids[KN_POLICY_MAX_PEERS];
    int n = 0;
    double sum_x = 0.0, sum_y = 0.0, sum_z = 0.0;
    for (int i = 0; i < ctx->peer_count; i++) {
        const kn_policy_peer_t *p = &ctx->peers[i];
        if (!p->seen || !p->alive) continue;
        if (p->sid == self->sid || (self->team > 0 && p->team == self->team)) {
            ally_sids[n++] = p->sid;
            sum_x += p->x;
            sum_y += p->y;
            sum_z += p->z;
        }
    }
    if (n <= 0) return KN_SQUAD_ROLE_POINT;
    bb->alive_count = n;
    bb->centroid[0] = sum_x / (double)n;
    bb->centroid[1] = sum_y / (double)n;
    bb->centroid[2] = sum_z / (double)n;

    if (n == 1) return KN_SQUAD_ROLE_POINT;
    for (int i = 0; i < n; i++) {
        for (int j = i + 1; j < n; j++) {
            if (ally_sids[j] < ally_sids[i]) {
                int32_t tmp = ally_sids[i];
                ally_sids[i] = ally_sids[j];
                ally_sids[j] = tmp;
            }
        }
    }
    int rank = 0;
    for (int i = 0; i < n; i++) {
        if (ally_sids[i] == self->sid) {
            rank = i;
            break;
        }
    }
    if (bb->obj_active && rank == 0) return KN_SQUAD_ROLE_OBJECTIVE;
    switch (rank % 4) {
        case 0: return KN_SQUAD_ROLE_POINT;
        case 1: return KN_SQUAD_ROLE_SUPPORT;
        case 2: return KN_SQUAD_ROLE_FLANKER;
        default: return KN_SQUAD_ROLE_LURKER;
    }
}

static void kn_squad_eval_decision(kn_policy_ctx_t *ctx,
                                   const kn_policy_peer_t *self,
                                   int has_visible_enemy,
                                   double dt,
                                   kn_squad_decision_t *out) {
    memset(out, 0, sizeof(*out));
    out->focus_sid = -1;
    out->trade_target_sid = -1;
    out->zero_wallhack_active = 1;
    if (!ctx || !self) return;

    kn_squad_blackboard_t *bb = ctx_active_squad(ctx);
    if (!bb) return;
    if (self->team > 0 && bb->team == 0) bb->team = self->team;

    ctx->flank_timer_s -= dt;
    if (ctx->flank_timer_s <= 0.0) {
        ctx->flank_side = (ctx->flank_side >= 0.0) ? -1.0 : 1.0;
        ctx->flank_timer_s = 6.0;
    }

    kn_squad_role_t role = kn_squad_assign_role(ctx, self, bb);
    out->role = role;
    out->focus_sid = bb->focus_sid;

    /* Find nearest alive teammate (only if team mode). */
    const kn_policy_peer_t *nearest_ally = NULL;
    double nearest_ally_d = 1e30;
    if (self->team > 0) {
        for (int i = 0; i < ctx->peer_count; i++) {
            const kn_policy_peer_t *p = &ctx->peers[i];
            if (!p->seen || !p->alive || p->sid == self->sid || p->team != self->team) continue;
            double d = hypot(p->x - self->x, p->z - self->z);
            if (d < nearest_ally_d) {
                nearest_ally_d = d;
                nearest_ally = p;
            }
        }
    }

    double hp_frac = (self->max_hp > 0.0) ? (self->hp / self->max_hp) : 1.0;

    /* 1. BreakPush suppression on coordinated enemy push. */
    if (bb->push_detected && (role == KN_SQUAD_ROLE_SUPPORT || role == KN_SQUAD_ROLE_FLANKER)) {
        out->should_suppress = 1;
        out->behaviour = KN_BEH_BREAK_PUSH;
    }

    /* 2. RetreatWhenOutnumbered */
    if (nearest_ally && hp_frac < 0.48 && bb->alive_count < bb->known_enemy_count) {
        out->behaviour = KN_BEH_RETREAT_OUTNUMBERED;
        out->has_rotate_goal = 1;
        out->rotate_goal[0] = nearest_ally->x;
        out->rotate_goal[1] = nearest_ally->y;
        out->rotate_goal[2] = nearest_ally->z;
        return;
    }

    /* 3. TradeOnContact (Support or sole bot trades pending kill within 3.5s). */
    const kn_squad_trade_t *pending = NULL;
    for (int i = bb->trade_count - 1; i >= 0; i--) {
        if (!bb->trades[i].traded && bb->trades[i].age_s <= KN_SQUAD_TRADE_WINDOW_S) {
            pending = &bb->trades[i];
            break;
        }
    }
    if (pending) {
        out->behaviour = KN_BEH_TRADE_ON_CONTACT;
        out->trade_target_sid = pending->killer_sid;
        out->has_rotate_goal = 1;
        out->rotate_goal[0] = pending->killer_pos[0];
        out->rotate_goal[1] = pending->killer_pos[1];
        out->rotate_goal[2] = pending->killer_pos[2];
        bb->rotate.active = 1;
        bb->rotate.holder_sid = self->sid;
        bb->rotate.goal_pos[0] = pending->killer_pos[0];
        bb->rotate.goal_pos[1] = pending->killer_pos[1];
        bb->rotate.goal_pos[2] = pending->killer_pos[2];
        bb->rotate.priority = 4;
        bb->rotate.age_s = 0.0;
        return;
    }

    const kn_squad_callout_t *fe =
        (bb->focus_sid >= 0) ? kn_squad_board_find_callout(bb, bb->focus_sid) : NULL;
    if (fe && fe->age_s > KN_SQUAD_CALLOUT_FRESH_S) fe = NULL;

    /* 4. Role-driven shared-blackboard routing (strictly from real callouts). */
    if (role == KN_SQUAD_ROLE_POINT && nearest_ally &&
        nearest_ally_d > KN_SQUAD_OVEREXTEND_DIST && bb->known_enemy_count >= 2 && fe) {
        out->behaviour = KN_BEH_AVOID_OVEREXTEND;
        out->has_rotate_goal = 1;
        out->rotate_goal[0] = 0.5 * (self->x + nearest_ally->x);
        out->rotate_goal[1] = self->y;
        out->rotate_goal[2] = 0.5 * (self->z + nearest_ally->z);
        out->hold_angle = 1;
        out->look_at[0] = fe->pos[0];
        out->look_at[1] = fe->pos[1];
        out->look_at[2] = fe->pos[2];
        return;
    }

    if (fe && !has_visible_enemy) {
        if (role == KN_SQUAD_ROLE_FLANKER) {
            double dx = fe->pos[0] - bb->centroid[0];
            double dz = fe->pos[2] - bb->centroid[2];
            double len = hypot(dx, dz);
            if (len < 1.0) len = 1.0;
            double px = (-dz / len) * ctx->flank_side * KN_SQUAD_FLANK_OFFSET;
            double pz = (dx / len) * ctx->flank_side * KN_SQUAD_FLANK_OFFSET;
            out->behaviour = KN_BEH_ROTATE_ON_CALLOUT;
            out->has_rotate_goal = 1;
            out->rotate_goal[0] = fe->pos[0] + px;
            out->rotate_goal[1] = fe->pos[1];
            out->rotate_goal[2] = fe->pos[2] + pz;
            double yaw = atan2(-(fe->pos[0] - self->x), -(fe->pos[2] - self->z));
            kn_squad_board_try_lock_angle(bb, self->sid, fe->enemy_sid, out->rotate_goal, yaw);
        } else if (role == KN_SQUAD_ROLE_LURKER &&
                   hypot(self->x - fe->pos[0], self->z - fe->pos[2]) <= KN_SQUAD_LURK_RANGE) {
            out->behaviour = KN_BEH_HOLD_ANGLE;
            out->hold_angle = 1;
            out->look_at[0] = fe->pos[0];
            out->look_at[1] = fe->pos[1];
            out->look_at[2] = fe->pos[2];
            double yaw = atan2(-(fe->pos[0] - self->x), -(fe->pos[2] - self->z));
            double self_pos[3] = {self->x, self->y, self->z};
            kn_squad_board_try_lock_angle(bb, self->sid, fe->enemy_sid, self_pos, yaw);
        } else {
            out->behaviour = KN_BEH_ROTATE_ON_CALLOUT;
            out->has_rotate_goal = 1;
            out->rotate_goal[0] = fe->pos[0];
            out->rotate_goal[1] = fe->pos[1];
            out->rotate_goal[2] = fe->pos[2];
            bb->rotate.active = 1;
            bb->rotate.holder_sid = self->sid;
            bb->rotate.goal_pos[0] = fe->pos[0];
            bb->rotate.goal_pos[1] = fe->pos[1];
            bb->rotate.goal_pos[2] = fe->pos[2];
            bb->rotate.priority = 2;
            bb->rotate.age_s = 0.0;
        }
        return;
    }

    if (bb->obj_active && !has_visible_enemy) {
        out->has_rotate_goal = 1;
        out->rotate_goal[0] = bb->obj_pos[0];
        out->rotate_goal[1] = bb->obj_pos[1];
        out->rotate_goal[2] = bb->obj_pos[2];
        if (role == KN_SQUAD_ROLE_OBJECTIVE) {
            out->behaviour = KN_BEH_HOLD_ANGLE;
            out->hold_angle = 1;
            out->look_at[0] = bb->obj_pos[0];
            out->look_at[1] = bb->obj_pos[1];
            out->look_at[2] = bb->obj_pos[2];
        }
    }
}

void kn_policy_ctx_set_squad_board(kn_policy_ctx_t *ctx, kn_squad_blackboard_t *bb) {
    if (!ctx) return;
    ctx->shared_squad = bb;
}

kn_squad_blackboard_t *kn_policy_ctx_squad_board(kn_policy_ctx_t *ctx) {
    return ctx_active_squad(ctx);
}

void kn_policy_ctx_squad_on_death(kn_policy_ctx_t *ctx, int32_t victim_sid,
                                  int32_t killer_sid) {
    if (!ctx) return;
    kn_squad_blackboard_t *bb = ctx_active_squad(ctx);
    const kn_policy_peer_t *self = (ctx->self_sid >= 0) ? peer_by_sid(ctx, ctx->self_sid) : NULL;
    const kn_policy_peer_t *vp = (victim_sid >= 0) ? peer_by_sid(ctx, victim_sid) : NULL;
    const kn_policy_peer_t *kp = (killer_sid >= 0) ? peer_by_sid(ctx, killer_sid) : NULL;
    int same_team = 0;
    if (self && vp) {
        if (vp->sid == self->sid) same_team = 1;
        else if (self->team > 0 && vp->team == self->team) same_team = 1;
    }
    double kpos[3];
    const double *kpos_ptr = NULL;
    if (kp && kp->seen) {
        kpos[0] = kp->x;
        kpos[1] = kp->y;
        kpos[2] = kp->z;
        kpos_ptr = kpos;
    }
    kn_squad_board_on_death(bb, victim_sid, killer_sid, kpos_ptr, same_team);
}

kn_squad_role_t kn_policy_ctx_last_role(const kn_policy_ctx_t *ctx) {
    return ctx ? ctx->last_squad_dec.role : KN_SQUAD_ROLE_POINT;
}

kn_squad_behaviour_t kn_policy_ctx_last_behaviour(const kn_policy_ctx_t *ctx) {
    return ctx ? ctx->last_squad_dec.behaviour : KN_BEH_NONE;
}

int32_t kn_policy_ctx_last_focus_sid(const kn_policy_ctx_t *ctx) {
    return ctx ? ctx->last_squad_dec.focus_sid : -1;
}

int kn_policy_ctx_last_squad_decision(const kn_policy_ctx_t *ctx,
                                      kn_squad_decision_t *out) {
    if (!ctx || !out) return -1;
    *out = ctx->last_squad_dec;
    return 0;
}

void kn_policy_squad_on_death(int32_t victim_sid, int32_t killer_sid) {
    kn_policy_ctx_squad_on_death(&g_default_ctx, victim_sid, killer_sid);
}

int kn_policy_last_role(void) {
    return (int)kn_policy_ctx_last_role(&g_default_ctx);
}

int kn_policy_last_behaviour(void) {
    return (int)kn_policy_ctx_last_behaviour(&g_default_ctx);
}

int32_t kn_policy_last_focus_sid(void) {
    return kn_policy_ctx_last_focus_sid(&g_default_ctx);
}

int kn_policy_last_squad_decision(kn_squad_decision_t *out) {
    return kn_policy_ctx_last_squad_decision(&g_default_ctx, out);
}

/* ------------------------------------------------------------------ */
/* Observation                                                         */
/* ------------------------------------------------------------------ */

/*
 * The closest living peer that WE CAN SEE, mirroring the server's fair-LOS
 * perception (kr-server/src/simbots.rs:1740 think()): only peers with a clear
 * line of sight and within 95 units become the target, and the target is
 * dropped entirely when nobody is visible.
 */
static double kn_enemy_aim_frac(const kn_policy_peer_t *p) {
    if (!p) return KN_AIM_FRAC_BODY;
    double speed = sqrt((double)p->vx * p->vx + (double)p->vz * p->vz);
    if (p->on_ground && speed < KN_AIM_FAST_SPEED) return KN_AIM_FRAC_HEAD;
    return KN_AIM_FRAC_BODY;
}

static float kn_weapon_range_for_id(int32_t weapon_id);

/*
 * Single canonical raw per-tick LOS check shared by pick_enemy, build_obs
 * (obs[25]), and kn_policy_ctx_input (has_visible_enemy).
 * Chest height 0.60 matches KrunkNative/shared/src/bot_policy.c:74-83.
 * Busts the cached result whenever self/enemy moves more than epsilon or
 * stance/aim_frac changes.
 */
static int kn_compute_raw_los(kn_policy_ctx_t *ctx,
                              const kn_policy_peer_t *self,
                              const kn_policy_peer_t *p,
                              double aim_pt_out[3]) {
    if (!ctx || !self || !p) return 0;
    const double eps = 1e-4;
    double aim_frac = kn_enemy_aim_frac(p);
    if (ctx->los_cache_valid &&
        ctx->los_cache_sid == p->sid &&
        ctx->los_cache_self_crouch == self->crouching &&
        ctx->los_cache_enemy_crouch == p->crouching &&
        fabs(ctx->los_cache_enemy_aim_frac - aim_frac) <= eps &&
        fabs(ctx->los_cache_self_pos[0] - self->x) <= eps &&
        fabs(ctx->los_cache_self_pos[1] - self->y) <= eps &&
        fabs(ctx->los_cache_self_pos[2] - self->z) <= eps &&
        fabs(ctx->los_cache_enemy_pos[0] - p->x) <= eps &&
        fabs(ctx->los_cache_enemy_pos[1] - p->y) <= eps &&
        fabs(ctx->los_cache_enemy_pos[2] - p->z) <= eps) {
        if (aim_pt_out) {
            aim_pt_out[0] = ctx->los_cache_aim_pt[0];
            aim_pt_out[1] = ctx->los_cache_aim_pt[1];
            aim_pt_out[2] = ctx->los_cache_aim_pt[2];
        }
        return ctx->los_cache_visible;
    }
    const kn_map_t *map = ctx_active_map(ctx);
    double head_pt[3] = {p->x, p->y + KN_PLAYER_HEIGHT * aim_frac, p->z};
    double chest_pt[3] = {p->x, p->y + KN_PLAYER_HEIGHT * 0.60, p->z};
    int vis = 1;
    double aim_pt[3] = {head_pt[0], head_pt[1], head_pt[2]};
    if (map) {
        double self_eye[3] = {
            self->x,
            self->y + (self->crouching ? (double)KN_CROUCH_EYE_HEIGHT : (double)KN_EYE_HEIGHT),
            self->z,
        };
        if (!kn_map_segment_blocked(map, self_eye, head_pt)) {
            vis = 1;
            aim_pt[0] = head_pt[0];
            aim_pt[1] = head_pt[1];
            aim_pt[2] = head_pt[2];
        } else if (!kn_map_segment_blocked(map, self_eye, chest_pt)) {
            vis = 1;
            aim_pt[0] = chest_pt[0];
            aim_pt[1] = chest_pt[1];
            aim_pt[2] = chest_pt[2];
        } else {
            vis = 0;
        }
    }
    ctx->los_cache_sid = p->sid;
    ctx->los_cache_valid = 1;
    ctx->los_cache_visible = vis;
    ctx->los_cache_aim_pt[0] = aim_pt[0];
    ctx->los_cache_aim_pt[1] = aim_pt[1];
    ctx->los_cache_aim_pt[2] = aim_pt[2];
    ctx->los_cache_self_pos[0] = self->x;
    ctx->los_cache_self_pos[1] = self->y;
    ctx->los_cache_self_pos[2] = self->z;
    ctx->los_cache_self_crouch = self->crouching;
    ctx->los_cache_enemy_pos[0] = p->x;
    ctx->los_cache_enemy_pos[1] = p->y;
    ctx->los_cache_enemy_pos[2] = p->z;
    ctx->los_cache_enemy_crouch = p->crouching;
    ctx->los_cache_enemy_aim_frac = aim_frac;
    if (aim_pt_out) {
        aim_pt_out[0] = aim_pt[0];
        aim_pt_out[1] = aim_pt[1];
        aim_pt_out[2] = aim_pt[2];
    }
    return vis;
}

static int peer_is_visible_enemy(kn_policy_ctx_t *ctx,
                                 const kn_policy_peer_t *self,
                                 const kn_policy_peer_t *p,
                                 double max_range) {
    if (!ctx || !self || !p) return 0;
    if (!p->seen || !p->alive) return 0;
    if (p->sid == self->sid) return 0;
    if (self->team > 0 && p->team > 0 && p->team == self->team) return 0;
    double dx = p->x - self->x;
    double dz = p->z - self->z;
    double d = sqrt(dx * dx + dz * dz);
    if (d > max_range) return 0;
    return kn_compute_raw_los(ctx, self, p, NULL);
}

static const kn_policy_peer_t *pick_enemy(kn_policy_ctx_t *ctx,
                                          const kn_policy_peer_t *self) {
    const kn_policy_peer_t *best = NULL;
    double best_d = 0.0;
    int best_vis = 0;
    double best_aim_pt[3] = {0.0, 0.0, 0.0};

    if (!self) return NULL;
    double max_range = (double)kn_weapon_range_for_id(self->weapon);
    if (max_range > 450.0) max_range = 450.0;
    if (max_range < 95.0) max_range = 95.0;

    for (int i = 0; i < ctx->peer_count; i++) {
        const kn_policy_peer_t *p = &ctx->peers[i];
        if (!peer_is_visible_enemy(ctx, self, p, max_range)) continue;
        double dx = p->x - self->x;
        double dz = p->z - self->z;
        double d = sqrt(dx * dx + dz * dz);
        if (!best || d < best_d) {
            best = p;
            best_d = d;
            best_vis = ctx->los_cache_visible;
            best_aim_pt[0] = ctx->los_cache_aim_pt[0];
            best_aim_pt[1] = ctx->los_cache_aim_pt[1];
            best_aim_pt[2] = ctx->los_cache_aim_pt[2];
        }
    }
    if (best) {
        ctx->los_cache_sid = best->sid;
        ctx->los_cache_valid = 1;
        ctx->los_cache_visible = best_vis;
        ctx->los_cache_aim_pt[0] = best_aim_pt[0];
        ctx->los_cache_aim_pt[1] = best_aim_pt[1];
        ctx->los_cache_aim_pt[2] = best_aim_pt[2];
    }
    return best;
}

/* Pick visible combat target with hysteresis: stick to locked_target_sid
 * until it dies, leaves range, or loses LOS for > KN_TARGET_LOCK_LOST_S (0.35s). */
static const kn_policy_peer_t *pick_enemy_hysteresis(kn_policy_ctx_t *ctx,
                                                     const kn_policy_peer_t *self,
                                                     double dt) {
    if (!ctx || !self) return NULL;
    double max_range = (double)kn_weapon_range_for_id(self->weapon);
    if (max_range > 450.0) max_range = 450.0;
    if (max_range < 95.0) max_range = 95.0;

    if (ctx->locked_target_sid >= 0) {
        kn_policy_peer_t *locked = peer_by_sid(ctx, ctx->locked_target_sid);
        if (!locked || !locked->seen || !locked->alive || locked->sid == self->sid ||
            (self->team > 0 && locked->team > 0 && locked->team == self->team) ||
            hypot(locked->x - self->x, locked->z - self->z) > max_range) {
            /* Dead / gone / out of range: release immediately for instant transfer. */
            ctx->locked_target_sid = -1;
            ctx->locked_target_lost_s = 0.0;
        } else if (peer_is_visible_enemy(ctx, self, locked, max_range)) {
            ctx->locked_target_lost_s = 0.0;
            return locked;
        } else {
            ctx->locked_target_lost_s += dt;
            if (ctx->locked_target_lost_s <= KN_TARGET_LOCK_LOST_S) {
                /* Hold lock reservation briefly without firing blindly. */
                return NULL;
            }
            ctx->locked_target_sid = -1;
            ctx->locked_target_lost_s = 0.0;
        }
    }

    const kn_policy_peer_t *best = pick_enemy(ctx, self);
    if (best) {
        ctx->locked_target_sid = best->sid;
        ctx->locked_target_lost_s = 0.0;
    }
    return best;
}

/* Weapon effective range table matching engine/kr-server/src/sim.rs::default_weapon_table(). */
static float kn_weapon_range_for_id(int32_t weapon_id) {
    static const float k_ranges[15] = {
        1000.0f, /* 0: Sniper Rifle */
        700.0f,  /* 1: Assault Rifle */
        700.0f,  /* 2: Pistol */
        700.0f,  /* 3: Submachine Gun */
        700.0f,  /* 4: Revolver */
        160.0f,  /* 5: Shotgun */
        700.0f,  /* 6: Machine Gun */
        1000.0f, /* 7: Semi Auto */
        800.0f,  /* 8: Rocket Launcher */
        500.0f,  /* 9: Akimbo Uzi */
        700.0f,  /* 10: Desert Eagle */
        700.0f,  /* 11: Alien Blaster */
        15.0f,   /* 12: Combat Knife */
        700.0f,  /* 13: Crossbow */
        900.0f,  /* 14: Famas */
    };
    if (weapon_id >= 0 && weapon_id < 15) return k_ranges[weapon_id];
    return 180.0f;
}

/* Per-weapon ADS capability matching KrunkNative client/src/editor/editor_data.c
 * `noAim` flags (Akimbo Uzi=9 has noAim=true; Combat Knife=12 is melee with no sight). */
int kn_policy_weapon_can_ads(int32_t weapon_id) {
    static const uint8_t k_can_ads[17] = {
        1, /* 0: Sniper Rifle (zoom 2.7) */
        1, /* 1: Assault Rifle (zoom 1.6) */
        1, /* 2: Pistol (zoom 1.4) */
        1, /* 3: Submachine Gun (zoom 1.65) */
        1, /* 4: Revolver (zoom 1.45) */
        1, /* 5: Shotgun (zoom 1.25) */
        1, /* 6: Machine Gun (zoom 1.3) */
        1, /* 7: Semi Auto (zoom 2.1) */
        1, /* 8: Rocket Launcher (zoom 1.5) */
        0, /* 9: Akimbo Uzi (noAim=true, akimbo=true) */
        1, /* 10: Desert Eagle (zoom 1.4) */
        1, /* 11: Alien Blaster (zoom 1.4) */
        0, /* 12: Combat Knife (melee, no sight) */
        1, /* 13: Crossbow (zoom 1.4) */
        1, /* 14: Famas (zoom 1.5) */
        1, /* 15: Sawed Off (zoom 1.25) */
        1, /* 16: Auto Pistol */
    };
    if (weapon_id >= 0 && weapon_id < 17) return (int)k_can_ads[weapon_id];
    return 0;
}

/* Minimum horizontal distance (units) to prefer ADS over hip-fire. */
static double kn_weapon_ads_min_dist(int32_t weapon_id) {
    if (weapon_id == 0 || weapon_id == 7) return 6.0;   /* Sniper / Semi Auto */
    if (weapon_id == 5 || weapon_id == 15) return 18.0; /* Shotgun / Sawed Off */
    return 10.0;
}

/* Zero-wallhack: pick_nearest_living_enemy() removed so unperceived enemies
 * behind walls NEVER leak into observation, escape scoring, or A* navigation.
 * Navigation uses ONLY self LOS, squad blackboard callouts (real LOS/damage),
 * last_seen_enemy_pos, objectives, or patrol waypoints. */

void kn_policy_build_feature_vector(const kn_bot_features_t *f, float o[48]) {
    if (!f || !o) return;
    float yaw_sin = isfinite(f->yaw) ? sinf(f->yaw) : 0.0f;
    float yaw_cos = isfinite(f->yaw) ? cosf(f->yaw) : 1.0f;
    o[0] = clamp_finite(f->self_pos[0] / KN_POS_SCALE, -5.0f, 5.0f);
    o[1] = clamp_finite(f->self_pos[1] / KN_POS_SCALE, -5.0f, 5.0f);
    o[2] = clamp_finite(f->self_pos[2] / KN_POS_SCALE, -5.0f, 5.0f);
    o[3] = clamp_finite(f->self_vel[0] / KN_VEL_SCALE, -3.0f, 3.0f);
    o[4] = clamp_finite(f->self_vel[1] / KN_VEL_SCALE, -3.0f, 3.0f);
    o[5] = clamp_finite(f->self_vel[2] / KN_VEL_SCALE, -3.0f, 3.0f);
    o[6] = clamp_finite(f->self_speed / KN_SPEED_SCALE, 0.0f, 3.0f);
    o[7] = f->on_ground ? 1.0f : 0.0f;
    o[8] = f->crouching ? 1.0f : 0.0f;
    o[9] = clamp_finite(f->slide_timer / KN_SLIDE_TIMER_SCALE, 0.0f, 1.0f);
    o[10] = f->can_slide ? 1.0f : 0.0f;
    o[11] = clamp_finite(f->ammo_ratio, 0.0f, 1.0f);
    o[12] = clamp_finite(f->hp_ratio, 0.0f, 1.0f);
    o[13] = f->reload_active ? 1.0f : 0.0f;
    o[14] = yaw_sin;
    o[15] = yaw_cos;
    o[16] = clamp_finite(f->pitch / KN_PITCH_SCALE, -1.0f, 1.0f);
    o[17] = f->has_enemy ? 1.0f : 0.0f;
    o[18] = clamp_finite(f->enemy_rel_pos[0] / KN_ENEMY_REL_POS_SCALE, -3.0f, 3.0f);
    o[19] = clamp_finite(f->enemy_rel_pos[1] / KN_ENEMY_REL_POS_SCALE, -3.0f, 3.0f);
    o[20] = clamp_finite(f->enemy_rel_pos[2] / KN_ENEMY_REL_POS_SCALE, -3.0f, 3.0f);
    o[21] = clamp_finite(f->enemy_rel_vel[0] / KN_ENEMY_REL_VEL_SCALE, -3.0f, 3.0f);
    o[22] = clamp_finite(f->enemy_rel_vel[1] / KN_ENEMY_REL_VEL_SCALE, -3.0f, 3.0f);
    o[23] = clamp_finite(f->enemy_rel_vel[2] / KN_ENEMY_REL_VEL_SCALE, -3.0f, 3.0f);
    o[24] = clamp_finite(f->enemy_dist / KN_ENEMY_DIST_SCALE, 0.0f, 3.0f);
    o[25] = f->enemy_los ? 1.0f : 0.0f;
    o[26] = clamp_finite(f->enemy_yaw_err / KN_ENEMY_YAW_ERR_SCALE, -1.0f, 1.0f);
    o[27] = clamp_finite(f->enemy_pitch_err / KN_ENEMY_PITCH_ERR_SCALE, -1.0f, 1.0f);
    o[28] = clamp_finite(f->enemy_hp_ratio, 0.0f, 1.0f);
    for (int i = 0; i < 8; i++) {
        o[29 + i] = clamp_finite(f->rays_8[i], 0.0f, 1.0f);
    }
    o[37] = clamp_finite(f->weapon_class / KN_WEAPON_CLASS_SCALE, 0.0f, 1.0f);
    o[38] = clamp_finite(f->weapon_range / KN_WEAPON_RANGE_SCALE, 0.0f, 2.0f);
    o[39] = clamp_finite(f->bhop_chain / KN_BHOP_CHAIN_SCALE, 0.0f, 2.0f);
    o[40] = clamp_finite(f->arc_clearance, 0.0f, 1.0f);
    o[41] = clamp_finite(f->threat_yaw_err / KN_THREAT_YAW_ERR_SCALE, -1.0f, 1.0f);
    o[42] = clamp_finite(f->goal_dist / KN_GOAL_DIST_SCALE, 0.0f, 3.0f);
    o[43] = clamp_finite(
        (f->goal_yaw_err + f->next_turn_angle * KN_NEXT_TURN_WEIGHT) / KN_GOAL_YAW_ERR_SCALE,
        -1.0f, 1.0f);
    o[44] = clamp_finite(f->stuck_ratio, 0.0f, 1.0f);
    o[45] = clamp_finite(f->behavior_code, 0.0f, 1.0f);
    o[46] = clamp_finite(f->air_time / KN_AIR_TIME_SCALE, 0.0f, 1.0f);
    o[47] = isfinite(f->strafe_phase) ? sinf(f->strafe_phase) : 0.0f;
}

/* Build the canonical 48-float observation vector. */
static void build_obs(kn_policy_ctx_t *ctx, const kn_policy_peer_t *self,
                      const kn_policy_peer_t *enemy, float o[KR_BOT_OBS_DIM]) {
    const kn_map_t *map = ctx_active_map(ctx);
    double dt = ctx->last_dt_s;
    if (!(dt > 0.0) || dt > 0.5) dt = 0.05;

    kn_bot_features_t feat;
    memset(&feat, 0, sizeof(feat));
    feat.on_ground = 1;
    feat.can_slide = 1;
    feat.ammo_ratio = 1.0f;
    feat.hp_ratio = 1.0f;
    feat.enemy_dist = 100.0f;
    feat.enemy_hp_ratio = 1.0f;
    for (int i = 0; i < 8; i++) feat.rays_8[i] = 1.0f;
    feat.weapon_range = 100.0f;
    feat.arc_clearance = 1.0f;

    /*
     * The speed feature is HORIZONTAL only: the collector computes
     * hspd = self_vel[0].hypot(self_vel[2]) (collect_real_map_rollouts.rs:576),
     * not the 3D speed.
     */
    double cur_yaw = 0.0;
    double cur_pitch = 0.0;
    if (self) {
        /* Detect respawn teleport and resync aim/stuck state cleanly. */
        if (ctx->last_pos_valid &&
            hypot(self->x - ctx->last_pos[0], self->z - ctx->last_pos[2]) > 40.0) {
            ctx->want_yaw = wrap_pi(self->yaw);
            ctx->want_pitch = 0.0;
            ctx->yaw_vel = 0.0;
            ctx->pitch_vel = 0.0;
            ctx->yaw_acc = 0.0;
            ctx->pitch_acc = 0.0;
            ctx->locked_target_sid = -1;
            ctx->locked_target_lost_s = 0.0;
            ctx->clear_active = 0;
            ctx->clear_timer_s = 0.0;
            ctx->stuck_s = 0.0;
            ctx->stuck_window_s = 0.0;
            ctx->stuck_anchor_valid = 0;
            ctx->escape_timer_s = 0.0;
        }
        cur_yaw = ctx->want_valid ? ctx->want_yaw : wrap_pi(self->yaw);
        cur_pitch = ctx->want_valid ? ctx->want_pitch : self->pitch;

        feat.self_pos[0] = (float)self->x;
        feat.self_pos[1] = (float)self->y;
        feat.self_pos[2] = (float)self->z;
        feat.self_vel[0] = (float)self->vx;
        feat.self_vel[1] = (float)self->vy;
        feat.self_vel[2] = (float)self->vz;
        feat.self_speed = (float)sqrt(self->vx * self->vx + self->vz * self->vz);
        feat.on_ground = self->on_ground ? 1 : 0;
        feat.crouching = self->crouching ? 1 : 0;
        feat.hp_ratio = (self->max_hp > 0.0) ? (float)(self->hp / self->max_hp) : 1.0f;
        feat.yaw = isfinite((float)cur_yaw) ? (float)cur_yaw : 0.0f;
        feat.pitch = isfinite((float)cur_pitch) ? (float)cur_pitch : 0.0f;
        feat.weapon_class = (self->weapon >= 0) ? (float)self->weapon : 0.0f;
        feat.weapon_range = kn_weapon_range_for_id(self->weapon);

        /* Track bhop_chain (o[39]) and air_time (o[46]). */
        if (self->on_ground) {
            ctx->air_time = 0.0;
            ctx->ground_time += dt;
            if (ctx->ground_time > 0.25) ctx->bhop_chain = 0.0f;
        } else {
            if (ctx->prev_on_ground_valid && ctx->prev_on_ground) {
                ctx->bhop_chain += 1.0f;
                if (ctx->bhop_chain > 20.0f) ctx->bhop_chain = 20.0f;
            }
            ctx->ground_time = 0.0;
            ctx->air_time += dt;
            if (ctx->air_time > 3.0) ctx->air_time = 3.0;
        }
        ctx->prev_on_ground = self->on_ground ? 1 : 0;
        ctx->prev_on_ground_valid = 1;

        /* Track stuck_s (o[44]) over a 0.60s window so 60 Hz ticks between
         * 1 Hz server SYNC_PLAYER frames do not falsely trigger stuck. */
        if (!ctx->stuck_anchor_valid) {
            ctx->stuck_anchor[0] = self->x;
            ctx->stuck_anchor[1] = self->y;
            ctx->stuck_anchor[2] = self->z;
            ctx->stuck_anchor_valid = 1;
            ctx->stuck_window_s = 0.0;
        } else {
            ctx->stuck_window_s += dt;
            if (ctx->stuck_window_s >= 0.60) {
                double moved = hypot(self->x - ctx->stuck_anchor[0],
                                     self->z - ctx->stuck_anchor[2]);
                if (moved < 2.5) {
                    ctx->stuck_s += ctx->stuck_window_s;
                    if (ctx->stuck_s > KN_STUCK_TRIGGER_S * 2.0) {
                        ctx->stuck_s = KN_STUCK_TRIGGER_S * 2.0;
                    }
                } else {
                    ctx->stuck_s -= ctx->stuck_window_s * 2.0;
                    if (ctx->stuck_s < 0.0) ctx->stuck_s = 0.0;
                }
                ctx->stuck_anchor[0] = self->x;
                ctx->stuck_anchor[1] = self->y;
                ctx->stuck_anchor[2] = self->z;
                ctx->stuck_window_s = 0.0;
            }
        }
        ctx->last_pos[0] = self->x;
        ctx->last_pos[1] = self->y;
        ctx->last_pos[2] = self->z;
        ctx->last_pos_valid = 1;

        /* Track damage memory for threat_yaw_err (o[41]): require visible enemy or recent LOS, never a blind peer behind walls. */
        if (ctx->prev_self_hp_valid && self->hp < ctx->prev_self_hp) {
            kn_squad_blackboard_t *bb = ctx_active_squad(ctx);
            if (enemy) {
                ctx->last_damaged_from[0] = enemy->x;
                ctx->last_damaged_from[1] = enemy->y;
                ctx->last_damaged_from[2] = enemy->z;
                ctx->has_damaged_from = 1;
                ctx->damage_memory_s = KN_DAMAGE_MEMORY_S;
                ctx->last_damage_enemy_sid = enemy->sid;
                if (bb) {
                    double epos[3] = {enemy->x, enemy->y, enemy->z};
                    double evel[3] = {enemy->vx, enemy->vy, enemy->vz};
                    kn_squad_board_post_callout(bb, self->sid, enemy->sid, epos, evel,
                                                enemy->hp, enemy->max_hp, 1, 1);
                }
            } else if (ctx->has_last_seen_enemy && ctx->last_seen_age_s <= 3.0) {
                ctx->last_damaged_from[0] = ctx->last_seen_enemy_pos[0];
                ctx->last_damaged_from[1] = ctx->last_seen_enemy_pos[1];
                ctx->last_damaged_from[2] = ctx->last_seen_enemy_pos[2];
                ctx->has_damaged_from = 1;
                ctx->damage_memory_s = KN_DAMAGE_MEMORY_S;
                if (bb && ctx->last_damage_enemy_sid >= 0) {
                    kn_squad_board_post_callout(bb, self->sid, ctx->last_damage_enemy_sid,
                                                ctx->last_seen_enemy_pos, NULL,
                                                -1.0, 100.0, 0, 1);
                }
            }
        }
        ctx->prev_self_hp = self->hp;
        ctx->prev_self_hp_valid = 1;
    }

    if (ctx->damage_memory_s > 0.0) {
        ctx->damage_memory_s -= dt;
        if (ctx->damage_memory_s <= 0.0) {
            ctx->damage_memory_s = 0.0;
            ctx->has_damaged_from = 0;
        }
    }

    /* Advance strafe_phase at canonical 2.8 rad/s mod 2*PI (o[47]). */
    ctx->strafe_phase = fmod(ctx->strafe_phase + dt * KN_STRAFE_PHASE_RATE, KN_TWO_PI);
    if (ctx->strafe_phase < 0.0) ctx->strafe_phase += KN_TWO_PI;

    int has_los = 0;
    int perceived = 0;
    if (enemy && self) {
        float rx = (float)(enemy->x - self->x);
        float ry = (float)(enemy->y - self->y);
        float rz = (float)(enemy->z - self->z);
        float rvx = (float)(enemy->vx - self->vx);
        float rvy = (float)(enemy->vy - self->vy);
        float rvz = (float)(enemy->vz - self->vz);
        double dist = sqrt((double)(enemy->x - self->x) * (enemy->x - self->x) +
                           (double)(enemy->z - self->z) * (enemy->z - self->z));

        double self_eye[3] = {
            self->x,
            self->y + (self->crouching ? (double)KN_CROUCH_EYE_HEIGHT : (double)KN_EYE_HEIGHT),
            self->z,
        };
        double enemy_eye[3] = {enemy->x, enemy->y + KN_PLAYER_HEIGHT * kn_enemy_aim_frac(enemy), enemy->z};
        has_los = kn_compute_raw_los(ctx, self, enemy, enemy_eye);
        if (!enemy->alive) has_los = 0;

        double yaw_to = atan2(-(enemy->x - self->x), -(enemy->z - self->z));
        float yaw_err = (float)wrap_pi(yaw_to - cur_yaw);

        int reacted = kn_react_update(ctx, has_los, enemy->sid, dt);
        ctx->last_reacted = reacted;
        perceived = (has_los && reacted) ? 1 : 0;

        if (has_los) {
            ctx->last_seen_enemy_pos[0] = enemy->x;
            ctx->last_seen_enemy_pos[1] = enemy->y;
            ctx->last_seen_enemy_pos[2] = enemy->z;
            ctx->has_last_seen_enemy = 1;
            ctx->last_seen_age_s = 0.0;
            ctx->last_damage_enemy_sid = enemy->sid;
            /* Post verified real-LOS contact callout to the squad blackboard. */
            kn_squad_blackboard_t *bb = ctx_active_squad(ctx);
            if (bb) {
                double epos[3] = {enemy->x, enemy->y, enemy->z};
                double evel[3] = {enemy->vx, enemy->vy, enemy->vz};
                kn_squad_board_post_callout(bb, self->sid, enemy->sid, epos, evel,
                                            enemy->hp, enemy->max_hp, 1, 0);
            }
        } else {
            ctx->last_seen_age_s += dt;
            if (ctx->last_seen_age_s > 999.0) ctx->last_seen_age_s = 999.0;
        }

        if (has_los) {
            feat.has_enemy = 1;
            feat.enemy_rel_pos[0] = rx;
            feat.enemy_rel_pos[1] = ry;
            feat.enemy_rel_pos[2] = rz;
            feat.enemy_rel_vel[0] = rvx;
            feat.enemy_rel_vel[1] = rvy;
            feat.enemy_rel_vel[2] = rvz;
            feat.enemy_dist = (float)dist;
            feat.enemy_los = has_los ? 1 : 0;
            feat.enemy_yaw_err = yaw_err;
            double horiz = dist > 1e-6 ? dist : 0.1;
            double pitch_to = atan2(enemy_eye[1] - self_eye[1], horiz);
            if (pitch_to > 0.78) pitch_to = 0.78;
            if (pitch_to < -0.78) pitch_to = -0.78;
            feat.enemy_pitch_err = (float)wrap_pi(pitch_to - cur_pitch);
            feat.enemy_hp_ratio =
                (enemy->max_hp > 0.0) ? (float)(enemy->hp / enemy->max_hp) : 1.0f;
        }
    } else {
        (void)kn_react_update(ctx, 0, -1, dt);
        ctx->last_reacted = 0;
        ctx->last_seen_age_s += dt;
        if (ctx->last_seen_age_s > 999.0) ctx->last_seen_age_s = 999.0;
    }

    double dirs[8][3];
    double sy = sin((double)feat.yaw);
    double cy = cos((double)feat.yaw);
    double fx = -sy, fz = -cy;
    double rx_dir = cy, rz_dir = -sy;
    const double d45 = 0.70710678118654752440;
    dirs[0][0] = fx;                  dirs[0][1] = 0.0; dirs[0][2] = fz;
    dirs[1][0] = (fx + rx_dir) * d45; dirs[1][1] = 0.0; dirs[1][2] = (fz + rz_dir) * d45;
    dirs[2][0] = rx_dir;              dirs[2][1] = 0.0; dirs[2][2] = rz_dir;
    dirs[3][0] = (rx_dir - fx) * d45; dirs[3][1] = 0.0; dirs[3][2] = (rz_dir - fz) * d45;
    dirs[4][0] = -fx;                 dirs[4][1] = 0.0; dirs[4][2] = -fz;
    dirs[5][0] = (-fx - rx_dir) * d45;dirs[5][1] = 0.0; dirs[5][2] = (-fz - rz_dir) * d45;
    dirs[6][0] = -rx_dir;             dirs[6][1] = 0.0; dirs[6][2] = -rz_dir;
    dirs[7][0] = (fx - rx_dir) * d45; dirs[7][1] = 0.0; dirs[7][2] = (fz - rz_dir) * d45;

    if (self && map) {
        double orig[3];
        orig[0] = self->x;
        orig[1] = self->y + (self->crouching ? (double)KN_CROUCH_EYE_HEIGHT
                                             : (double)KN_EYE_HEIGHT);
        orig[2] = self->z;
        for (int i = 0; i < 8; i++) {
            double d = kn_map_ray_distance(map, orig, dirs[i], KN_RAY_MAX_DIST);
            feat.rays_8[i] = clamp_finite((float)(d / KN_RAY_MAX_DIST), 0.0f, 1.0f);
        }
    }

    /* o[39]: bhop_chain, o[40]: arc_clearance = min(ray_0, ray_1, ray_7) */
    feat.bhop_chain = ctx->bhop_chain;
    float arc = feat.rays_8[0];
    if (feat.rays_8[1] < arc) arc = feat.rays_8[1];
    if (feat.rays_8[7] < arc) arc = feat.rays_8[7];
    feat.arc_clearance = arc;

    /* o[41]: threat_yaw_err */
    if (self && ctx->has_damaged_from) {
        double tyaw = atan2(-(ctx->last_damaged_from[0] - self->x),
                            -(ctx->last_damaged_from[2] - self->z));
        feat.threat_yaw_err = (float)wrap_pi(tyaw - cur_yaw);
    }

    /* o[42..43]: goal_dist and goal_yaw_err_with_turn */
    if (ctx->escape_timer_s > 0.0) {
        ctx->escape_timer_s -= dt;
        if (ctx->escape_timer_s < 0.0) ctx->escape_timer_s = 0.0;
    }
    if (self) {
        double prev_goal_yaw = ctx->goal_valid
                                   ? atan2(-(ctx->goal_pos[0] - self->x),
                                           -(ctx->goal_pos[2] - self->z))
                                   : cur_yaw;
        int updated_goal = 0;
        if (!has_los && (ctx->stuck_s >= KN_STUCK_TRIGGER_S || feat.rays_8[0] < 0.28f ||
                         feat.arc_clearance < 0.20f)) {
            if (ctx->escape_timer_s <= 0.0) {
                /* Zero-wallhack: escape scoring uses only real-LOS/callout info,
                 * never unperceived enemy positions behind walls. */
                const kn_squad_blackboard_t *bb = ctx_active_squad_const(ctx);
                const kn_squad_callout_t *fc =
                    (bb && bb->focus_sid >= 0)
                        ? kn_squad_board_find_callout(bb, bb->focus_sid)
                        : NULL;
                if (fc && fc->age_s > KN_SQUAD_CALLOUT_FRESH_S) fc = NULL;
                int best_ray = 0;
                double best_score = -1e9;
                for (int i = 0; i < 8; i++) {
                    double score = (double)feat.rays_8[i];
                    if (i == 0 && feat.rays_8[0] < 0.25f) score -= 0.5;
                    if (i == 4) score -= 0.15; /* prefer turning left/right over backing straight up */
                    if (fc) {
                        double ndx = fc->pos[0] - self->x;
                        double ndz = fc->pos[2] - self->z;
                        double nd = hypot(ndx, ndz);
                        if (nd > 1e-3) {
                            double align = (dirs[i][0] * ndx + dirs[i][2] * ndz) / nd;
                            score += 0.25 * align;
                        }
                    }
                    if (score > best_score) {
                        best_score = score;
                        best_ray = i;
                    }
                }
                double step_d = 45.0 * (double)feat.rays_8[best_ray];
                if (step_d < 15.0) step_d = 15.0;
                ctx->escape_pos[0] = self->x + dirs[best_ray][0] * step_d;
                ctx->escape_pos[1] = self->y;
                ctx->escape_pos[2] = self->z + dirs[best_ray][2] * step_d;
                ctx->escape_timer_s = 1.4;
            }
        }
        if (!has_los && ctx->escape_timer_s > 0.0) {
            double edist = hypot(ctx->escape_pos[0] - self->x, ctx->escape_pos[2] - self->z);
            if (edist < 5.0) {
                ctx->escape_timer_s = 0.0;
            } else {
                ctx->goal_pos[0] = ctx->escape_pos[0];
                ctx->goal_pos[1] = ctx->escape_pos[1];
                ctx->goal_pos[2] = ctx->escape_pos[2];
                ctx->goal_valid = 1;
                updated_goal = 1;
            }
        }
        if (!updated_goal) {
            /* Zero-wallhack: only set goal from real-LOS enemy, recent self
             * sighting, or a fresh teammate callout on the squad blackboard. */
            const kn_squad_blackboard_t *bb = ctx_active_squad_const(ctx);
            const kn_squad_callout_t *fc =
                (bb && bb->focus_sid >= 0)
                    ? kn_squad_board_find_callout(bb, bb->focus_sid)
                    : NULL;
            if (fc && fc->age_s > KN_SQUAD_CALLOUT_FRESH_S) fc = NULL;

            if (enemy && has_los) {
                ctx->goal_pos[0] = enemy->x;
                ctx->goal_pos[1] = enemy->y;
                ctx->goal_pos[2] = enemy->z;
                ctx->goal_valid = 1;
                updated_goal = 1;
            } else if (ctx->has_last_seen_enemy && ctx->last_seen_age_s <= 2.5) {
                ctx->goal_pos[0] = ctx->last_seen_enemy_pos[0];
                ctx->goal_pos[1] = ctx->last_seen_enemy_pos[1];
                ctx->goal_pos[2] = ctx->last_seen_enemy_pos[2];
                ctx->goal_valid = 1;
                updated_goal = 1;
            } else if (fc) {
                ctx->goal_pos[0] = fc->pos[0];
                ctx->goal_pos[1] = fc->pos[1];
                ctx->goal_pos[2] = fc->pos[2];
                ctx->goal_valid = 1;
                updated_goal = 1;
            } else if (bb && bb->obj_active) {
                ctx->goal_pos[0] = bb->obj_pos[0];
                ctx->goal_pos[1] = bb->obj_pos[1];
                ctx->goal_pos[2] = bb->obj_pos[2];
                ctx->goal_valid = 1;
                updated_goal = 1;
            }
        }
        if (!updated_goal) {
            double cur_gdist = ctx->goal_valid
                                   ? hypot(ctx->goal_pos[0] - self->x, ctx->goal_pos[2] - self->z)
                                   : 0.0;
            if (!ctx->goal_valid || cur_gdist < 6.0 || ctx->stuck_s > KN_STUCK_TRIGGER_S) {
                int best_ray = 0;
                for (int i = 1; i < 8; i++) {
                    if (feat.rays_8[i] > feat.rays_8[best_ray]) best_ray = i;
                }
                double step_d = 40.0 * (double)feat.rays_8[best_ray];
                if (step_d < 10.0) step_d = 10.0;
                ctx->goal_pos[0] = self->x + dirs[best_ray][0] * step_d;
                ctx->goal_pos[1] = self->y;
                ctx->goal_pos[2] = self->z + dirs[best_ray][2] * step_d;
                ctx->goal_valid = 1;
            }
        }
        double gdx = ctx->goal_pos[0] - self->x;
        double gdz = ctx->goal_pos[2] - self->z;
        double gdist = hypot(gdx, gdz);
        double gyaw = (gdist > 1e-3) ? atan2(-gdx, -gdz) : cur_yaw;
        ctx->next_turn_angle = (float)wrap_pi(gyaw - prev_goal_yaw);
        feat.goal_dist = (float)gdist;
        feat.goal_yaw_err = (float)wrap_pi(gyaw - cur_yaw);
        feat.next_turn_angle = ctx->next_turn_angle;
    }

    /* o[44]: stuck_ratio */
    feat.stuck_ratio = clamp_finite((float)(ctx->stuck_s / KN_STUCK_TRIGGER_S), 0.0f, 1.0f);

    /* o[45]: behavior_code (matches offline_lobby_farm.rs) */
    if (feat.ammo_ratio <= 0.0f || feat.reload_active ||
        (feat.ammo_ratio <= KN_LOW_AMMO_SAFE_RELOAD_RATIO && !has_los)) {
        feat.behavior_code = 0.85f;
    } else if (feat.hp_ratio <= KN_LOW_HP_RETREAT_RATIO) {
        feat.behavior_code = 1.0f;
    } else if (perceived) {
        feat.behavior_code = 0.5f;
    } else {
        feat.behavior_code = 0.0f;
    }

    /* o[46]: air_time, o[47]: strafe_phase */
    feat.air_time = (float)ctx->air_time;
    feat.strafe_phase = (float)ctx->strafe_phase;

    kn_policy_build_feature_vector(&feat, o);
}

void kn_policy_ctx_build_obs(kn_policy_ctx_t *ctx, double dt_ms, float out[48]) {
    if (!ctx || !out) return;
    double dt = dt_ms / 1000.0;
    if (!(dt > 0.0) || dt > 0.5) dt = 0.05;
    ctx->last_dt_s = dt;
    ctx->los_cache_valid = 0;
    /* Tick owned squad blackboard (external shared boards are ticked by caller). */
    if (!ctx->shared_squad) {
        kn_squad_board_tick(&ctx->owned_squad, dt);
    }

    const kn_policy_peer_t *self = (ctx->self_sid >= 0) ? peer_by_sid(ctx, ctx->self_sid) : NULL;
    const kn_policy_peer_t *enemy = self ? pick_enemy_hysteresis(ctx, self, dt) : NULL;
    build_obs(ctx, self, enemy, out);
}

/* ------------------------------------------------------------------ */
/* The seam                                                            */
/* ------------------------------------------------------------------ */

int kn_policy_ctx_input(kn_policy_ctx_t *ctx, double dt_ms, double *out_pitch_milli,
                        double *out_yaw_milli, int *out_move_dir, int *out_shoot,
                        int *out_reload) {
    if (!ctx || !out_pitch_milli || !out_yaw_milli || !out_move_dir || !out_shoot || !out_reload) {
        return -1;
    }
    if (kn_policy_ctx_ensure_init(ctx) != 0) return -1;
    kn_policy_maybe_hot_reload();

    double dt = dt_ms / 1000.0;
    if (!(dt > 0.0) || dt > 0.5) dt = 0.05;
    ctx->last_dt_s = dt;
    ctx->los_cache_valid = 0;

    /* Tick owned squad blackboard (external shared boards are ticked by caller). */
    if (!ctx->shared_squad) {
        kn_squad_board_tick(&ctx->owned_squad, dt);
    }

    const kn_policy_peer_t *self = (ctx->self_sid >= 0) ? peer_by_sid(ctx, ctx->self_sid) : NULL;
    const kn_policy_peer_t *enemy = self ? pick_enemy_hysteresis(ctx, self, dt) : NULL;

    float obs[KR_BOT_OBS_DIM];
    build_obs(ctx, self, enemy, obs);

    float infer_obs[KR_BOT_OBS_DIM];
    memcpy(infer_obs, obs, sizeof(obs));
    if (g_legacy_zero_tail_obs) {
        for (int i = 38; i < KR_BOT_OBS_DIM; i++) infer_obs[i] = 0.0f;
    }

    KrBotDecision dec;
    memset(&dec, 0, sizeof(dec));
    if (kr_bot_core_infer(infer_obs, KR_BOT_OBS_DIM, &dec) != KR_BOT_OK) return -1;
    ctx->inferences++;

    const kn_map_t *map = ctx_active_map(ctx);

    /* Decay per-ctx stuck cell penalties. */
    for (int i = 0; i < ctx->pen_count; ) {
        ctx->pen_ttl[i] -= dt;
        if (ctx->pen_ttl[i] <= 0.0) {
            ctx->pen_count--;
            if (i < ctx->pen_count) {
                ctx->pen_pts[i][0] = ctx->pen_pts[ctx->pen_count][0];
                ctx->pen_pts[i][1] = ctx->pen_pts[ctx->pen_count][1];
                ctx->pen_pts[i][2] = ctx->pen_pts[ctx->pen_count][2];
                ctx->pen_ttl[i] = ctx->pen_ttl[ctx->pen_count];
            }
        } else {
            i++;
        }
    }

    /* Aim: start from policy delta integrated against current view angles. */
    if (!ctx->want_valid && self) {
        ctx->want_yaw = wrap_pi(self->yaw);
        ctx->want_pitch = self->pitch;
        ctx->prev_look_yaw = ctx->want_yaw;
        ctx->want_valid = 1;
    }

    /* Reuse the single canonical per-tick raw LOS truth from pick_enemy/build_obs. */
    int has_visible_enemy = 0;
    double target_aim_pt[3] = {0.0, 0.0, 0.0};
    if (enemy && self && enemy->alive && enemy->seen && enemy->sid != self->sid) {
        double horiz = hypot(enemy->x - self->x, enemy->z - self->z);
        double lead_t = horiz / 2200.0;
        if (lead_t > 0.08) lead_t = 0.08;
        if (lead_t < 0.0) lead_t = 0.0;
        double raw_aim_pt[3] = {0.0, 0.0, 0.0};
        if (kn_compute_raw_los(ctx, self, enemy, raw_aim_pt)) {
            has_visible_enemy = 1;
            target_aim_pt[0] = raw_aim_pt[0] + enemy->vx * lead_t;
            target_aim_pt[1] = raw_aim_pt[1] + enemy->vy * lead_t * 0.4;
            target_aim_pt[2] = raw_aim_pt[2] + enemy->vz * lead_t;
        }
    }

    /* Reaction delay gates ONLY trigger pull / combat aim slew, never obs[25]. */
    int engaged = (has_visible_enemy && ctx->last_reacted) ? 1 : 0;

    /* Evaluate macro tactical spine decision (role, trade trigger, callout
     * rotation, angle hold, overextend leash, outnumbered retreat). */
    kn_squad_decision_t sq_dec;
    kn_squad_eval_decision(ctx, self, has_visible_enemy, dt, &sq_dec);
    ctx->last_squad_dec = sq_dec;

    /* Move: start from neural policy's (forward, strafe) output for combat;
     * exploration/patrol will strictly follow A* waypoints below. */
    double fwd = dec.move_z;
    double right = dec.move_x;
    double mag = sqrt(fwd * fwd + right * right);
    if (mag < 0.25 && self) {
        /* Never stand still while alive: strafe in combat or push forward while exploring. */
        if (has_visible_enemy) {
            right = 0.75 * sin(ctx->strafe_phase);
            fwd = 0.30 * cos(ctx->strafe_phase * 0.5);
        } else {
            right = 0.0;
            fwd = 1.0;
        }
        mag = sqrt(fwd * fwd + right * right);
    }
    if (mag < 0.15) {
        *out_move_dir = 0;
    } else {
        double ang = atan2(right, fwd);
        long idx = lround(ang * 4.0 / 3.14159265358979323846);
        *out_move_dir = (int)(((idx % 8L) + 8L) % 8L);
    }

    int jump = dec.jump ? 1 : 0;
    int crouch = 0;
    double hspd = self ? hypot(self->vx, self->vz) : 0.0;

    /* Critically-damped target camera angles (populated by combat or A* patrol). */
    double cam_goal_yaw = ctx->want_yaw;
    double cam_goal_pitch = engaged ? ctx->want_pitch : clamp_d(ctx->want_pitch, -KN_EXPLORE_MAX_PITCH, KN_EXPLORE_MAX_PITCH);

    if (has_visible_enemy && self) {
        /* Combat camera: immediate eye-tracking during reaction window, zero raw neural jitter. */
        double self_eye_y = self->y + (self->crouching ? (double)KN_CROUCH_EYE_HEIGHT
                                                       : (double)KN_EYE_HEIGHT);
        double dx = target_aim_pt[0] - self->x;
        double dz = target_aim_pt[2] - self->z;
        double horiz = hypot(dx, dz);
        double tyaw = atan2(-dx, -dz);
        double tpitch = horiz > 1e-6 ? atan2(target_aim_pt[1] - self_eye_y, horiz) : 0.0;
        cam_goal_yaw = tyaw;
        cam_goal_pitch = clamp_d(tpitch, -KN_MAX_PITCH, KN_MAX_PITCH);
        ctx->clear_active = 0;
        ctx->clear_timer_s = 0.0;
    }

    if (self) {
        int gx = (int)floor(self->x / 12.0) + 16;
        int gz = (int)floor(self->z / 12.0) + 16;
        if (gx >= 0 && gx < 32 && gz >= 0 && gz < 32 && !ctx->visited_grid[gx][gz]) {
            ctx->visited_grid[gx][gz] = 1;
            ctx->visited_cells++;
        }
        if (hspd < 1.5) ctx->low_spd_s += dt;
        else ctx->low_spd_s = 0.0;
    }

    /* Anti-stuck detector: horiz displacement < 4.0 units over 0.60s window. */
    int nav_stuck_fired = 0;
    if (ctx->nav_escape_s > 0.0) {
        ctx->nav_escape_s -= dt;
        if (ctx->nav_escape_s < 0.0) ctx->nav_escape_s = 0.0;
    }
    if (self && !engaged) {
        if (!ctx->nav_stuck_anchor_valid) {
            ctx->nav_stuck_anchor[0] = self->x;
            ctx->nav_stuck_anchor[1] = self->y;
            ctx->nav_stuck_anchor[2] = self->z;
            ctx->nav_stuck_anchor_valid = 1;
            ctx->nav_stuck_window_s = 0.0;
        } else {
            ctx->nav_stuck_window_s += dt;
            if (ctx->nav_stuck_window_s >= KN_NAV_STUCK_WINDOW_S) {
                double disp = hypot(self->x - ctx->nav_stuck_anchor[0],
                                    self->z - ctx->nav_stuck_anchor[2]);
                if (disp > 8.0) {
                    ctx->nav_escape_count = 0;
                }
                if (disp < KN_NAV_STUCK_DISP) {
                    nav_stuck_fired = 1;
                    ctx->nav_escape_count++;
                    ctx->clear_active = 0;
                    ctx->clear_timer_s = 0.0;
                    /* Penalize stuck cell for 10s so A* routes around it. */
                    if (ctx->pen_count < KN_PEN_MAX) {
                        ctx->pen_pts[ctx->pen_count][0] = self->x;
                        ctx->pen_pts[ctx->pen_count][1] = self->y;
                        ctx->pen_pts[ctx->pen_count][2] = self->z;
                        ctx->pen_ttl[ctx->pen_count] = KN_PEN_TTL_S;
                        ctx->pen_count++;
                    }
                    ctx->nav_repath_s = 0.0;
                    ctx->nav_escape_s = 0.75;
                    /* Repeated snags reverse straight out of tight corners. */
                    if (ctx->nav_escape_count >= 2) {
                        double side = (ctx->nav_escape_count & 1) ? 0.6 : -0.6;
                        ctx->nav_escape_yaw = wrap_pi(ctx->want_yaw + KN_PI + side);
                    } else if (map) {
                        /* Pick widest open ray at BOTH eye and knee height. */
                        double orig_eye[3] = {
                            self->x,
                            self->y + (self->crouching ? (double)KN_CROUCH_EYE_HEIGHT : (double)KN_EYE_HEIGHT),
                            self->z,
                        };
                        double orig_knee[3] = {self->x, self->y + 3.5, self->z};
                        double best_d = -1.0;
                        double best_yaw = wrap_pi(ctx->want_yaw + KN_PI);
                        for (int ri = 0; ri < 8; ri++) {
                            double a = ctx->want_yaw + (double)ri * (KN_PI / 4.0);
                            double dvec[3] = {-sin(a), 0.0, -cos(a)};
                            double e_rd = kn_map_ray_distance(map, orig_eye, dvec, 45.0);
                            double k_rd = kn_map_ray_distance(map, orig_knee, dvec, 45.0);
                            double rd = (e_rd < k_rd) ? e_rd : k_rd;
                            if (ri == 0 || ri == 1 || ri == 7) rd *= 0.25;
                            if (rd > best_d) {
                                best_d = rd;
                                best_yaw = wrap_pi(a);
                            }
                        }
                        ctx->nav_escape_yaw = best_yaw;
                    } else {
                        ctx->nav_escape_yaw = wrap_pi(ctx->want_yaw + KN_PI);
                    }
                }
                ctx->nav_stuck_anchor[0] = self->x;
                ctx->nav_stuck_anchor[1] = self->y;
                ctx->nav_stuck_anchor[2] = self->z;
                ctx->nav_stuck_window_s = 0.0;
            }
        }
    } else if (engaged) {
        ctx->nav_stuck_window_s = 0.0;
        ctx->nav_stuck_anchor_valid = 0;
    }

    /* A* Navigation + Corner Pre-Aim + Patrol when no visible enemy is in LOS
     * (keeps combat eye-tracking active during the reaction window). */
    if (self && !has_visible_enemy) {
        ctx->nav_repath_s -= dt;
        ctx->patrol_age_s += dt;
        double self_pt[3] = {self->x, self->y, self->z};
        double desired_goal[3] = {0.0, 0.0, 0.0};
        int have_goal = 0;

        /* Priority 1: Squad tactical spine decision (trade-on-contact,
         * retreat outnumbered, avoid overextend, fresh teammate callout rotate,
         * objective hold) - strictly zero-wallhack. */
        if (sq_dec.has_rotate_goal) {
            desired_goal[0] = sq_dec.rotate_goal[0];
            desired_goal[1] = sq_dec.rotate_goal[1];
            desired_goal[2] = sq_dec.rotate_goal[2];
            if (hypot(desired_goal[0] - self->x, desired_goal[2] - self->z) > 8.0) {
                have_goal = 1;
            }
        }
        /* Priority 2: self's last seen enemy within 4s. */
        if (!have_goal && ctx->has_last_seen_enemy && ctx->last_seen_age_s <= 4.0) {
            desired_goal[0] = ctx->last_seen_enemy_pos[0];
            desired_goal[1] = ctx->last_seen_enemy_pos[1];
            desired_goal[2] = ctx->last_seen_enemy_pos[2];
            if (hypot(desired_goal[0] - self->x, desired_goal[2] - self->z) > 10.0) {
                have_goal = 1;
            }
        }
        /* Priority 3: patrol waypoint across the map (zero-wallhack: never
         * peeks at unseen living enemies behind walls). */
        if (!have_goal && map && kn_map_nav_node_count(map) > 0) {
            double pdist = ctx->patrol_valid
                               ? hypot(ctx->patrol_goal[0] - self->x,
                                       ctx->patrol_goal[2] - self->z)
                               : 0.0;
            if (!ctx->patrol_valid || pdist < 16.0 || ctx->patrol_age_s > 18.0 || nav_stuck_fired) {
                ctx->patrol_seed = ctx->patrol_seed * 1664525u + 1013904223u + (uint32_t)ctx->inferences;
                if (kn_map_nav_pick_patrol(map, self_pt, ctx->patrol_seed, ctx->patrol_goal)) {
                    ctx->patrol_valid = 1;
                    ctx->patrol_age_s = 0.0;
                }
            }
            if (ctx->patrol_valid) {
                desired_goal[0] = ctx->patrol_goal[0];
                desired_goal[1] = ctx->patrol_goal[1];
                desired_goal[2] = ctx->patrol_goal[2];
                have_goal = 1;
            }
        }

        /* Recompute A* path if needed. */
        int goal_moved = (!ctx->nav_goal_cached ||
                          hypot(desired_goal[0] - ctx->nav_goal_cache[0],
                                desired_goal[2] - ctx->nav_goal_cache[2]) > 16.0);
        if (have_goal && map && kn_map_nav_node_count(map) > 0 &&
            (ctx->nav_repath_s <= 0.0 || goal_moved || ctx->nav_path_idx >= ctx->nav_path_len)) {
            int nwp = kn_map_nav_find_path(map, self_pt, desired_goal,
                                           ctx->pen_pts, ctx->pen_count,
                                           ctx->nav_path, KN_NAV_MAX_WP);
            ctx->nav_path_len = nwp;
            ctx->nav_path_idx = 0;
            ctx->nav_prev_wp[0] = self->x;
            ctx->nav_prev_wp[1] = self->y;
            ctx->nav_prev_wp[2] = self->z;
            ctx->nav_prev_wp_valid = 1;
            ctx->nav_goal_cache[0] = desired_goal[0];
            ctx->nav_goal_cache[1] = desired_goal[1];
            ctx->nav_goal_cache[2] = desired_goal[2];
            ctx->nav_goal_cached = 1;
            ctx->nav_repath_s = 0.50;
        }

        /* Advance through reached or passed waypoints (KrunkNative bp_waypoint_done). */
        while (ctx->nav_path_idx < ctx->nav_path_len) {
            const double *wp = ctx->nav_path[ctx->nav_path_idx];
            double wp_d = hypot(wp[0] - self->x, wp[2] - self->z);
            int passed = ctx->nav_prev_wp_valid &&
                         kn_nav_waypoint_passed(self->x, self->y, self->z,
                                                ctx->nav_prev_wp, wp);
            if (wp_d < 9.0 || passed) {
                ctx->nav_prev_wp[0] = wp[0];
                ctx->nav_prev_wp[1] = wp[1];
                ctx->nav_prev_wp[2] = wp[2];
                ctx->nav_prev_wp_valid = 1;
                ctx->nav_path_idx++;
            } else {
                break;
            }
        }

        double steer_yaw = ctx->want_yaw;
        double look_yaw = ctx->want_yaw;
        double look_pitch = 0.0;
        int have_steer = 0;
        double self_eye_y = self->y + (self->crouching ? (double)KN_CROUCH_EYE_HEIGHT
                                                       : (double)KN_EYE_HEIGHT);
        double self_eye[3] = {self->x, self_eye_y, self->z};

        if (ctx->nav_escape_s > 0.0) {
            steer_yaw = ctx->nav_escape_yaw;
            look_yaw = ctx->nav_escape_yaw;
            look_pitch = 0.0;
            have_steer = 1;
            if (nav_stuck_fired || ctx->nav_escape_s > 0.55 || self->on_ground) jump = 1;
        } else if (ctx->nav_path_idx < ctx->nav_path_len) {
            /* Multi-waypoint LOS string-pulling: cut corners cleanly at body width. */
            int pull_idx = kn_nav_string_pull_idx(map, self->x, self->y, self->z,
                                                  ctx->nav_path, ctx->nav_path_len,
                                                  ctx->nav_path_idx, KN_NAV_LOOKAHEAD_MAX);
            if (pull_idx > ctx->nav_path_idx) {
                ctx->nav_prev_wp[0] = ctx->nav_path[pull_idx - 1][0];
                ctx->nav_prev_wp[1] = ctx->nav_path[pull_idx - 1][1];
                ctx->nav_prev_wp[2] = ctx->nav_path[pull_idx - 1][2];
                ctx->nav_prev_wp_valid = 1;
                ctx->nav_path_idx = pull_idx;
            }
            int idx = ctx->nav_path_idx;
            double wx = ctx->nav_path[idx][0] - self->x;
            double wz = ctx->nav_path[idx][2] - self->z;
            steer_yaw = atan2(-wx, -wz);

            /* Smoothly look ahead along the A* corridor's next 2nd/3rd waypoint
             * (pre-aiming upcoming corners at chest/head height). */
            double ax = ctx->nav_path[idx][0];
            double ay = ctx->nav_path[idx][1] + 8.5;
            double az = ctx->nav_path[idx][2];
            double w_sum = 0.45;
            ax *= w_sum;
            ay *= w_sum;
            az *= w_sum;
            for (int off = 1; off <= 2; off++) {
                int j = idx + off;
                if (j >= ctx->nav_path_len) break;
                double wpt[3] = {
                    ctx->nav_path[j][0],
                    ctx->nav_path[j][1] + 8.5,
                    ctx->nav_path[j][2],
                };
                if (!map || !kn_map_segment_blocked(map, self_eye, wpt)) {
                    double w = (off == 1) ? 0.35 : 0.20;
                    ax += wpt[0] * w;
                    ay += wpt[1] * w;
                    az += wpt[2] * w;
                    w_sum += w;
                }
            }
            ax /= w_sum;
            ay /= w_sum;
            az /= w_sum;
            double ldx = ax - self->x;
            double ldz = az - self->z;
            double lh = hypot(ldx, ldz);
            look_yaw = (lh > 1e-3) ? atan2(-ldx, -ldz) : steer_yaw;
            look_pitch = (lh > 1.0) ? clamp_d(atan2(ay - self_eye_y, lh),
                                              -KN_EXPLORE_MAX_PITCH, KN_EXPLORE_MAX_PITCH)
                                    : 0.0;
            have_steer = 1;
        } else if (have_goal) {
            double gx = desired_goal[0] - self->x;
            double gz = desired_goal[2] - self->z;
            double gh = hypot(gx, gz);
            steer_yaw = (gh > 1e-3) ? atan2(-gx, -gz) : ctx->want_yaw;
            look_yaw = steer_yaw;
            look_pitch = (gh > 1.0) ? clamp_d(atan2((desired_goal[1] + 8.5) - self_eye_y, gh),
                                              -KN_EXPLORE_MAX_PITCH, KN_EXPLORE_MAX_PITCH)
                                    : 0.0;
            have_steer = 1;
        }

        if (have_steer) {
            cam_goal_yaw = look_yaw;
            cam_goal_pitch = clamp_d(look_pitch, -KN_EXPLORE_MAX_PITCH, KN_EXPLORE_MAX_PITCH);
            double rem = wrap_pi(steer_yaw - ctx->want_yaw);
            double ang = -rem;
            long idx = lround(ang * 4.0 / 3.14159265358979323846);
            *out_move_dir = (int)(((idx % 8L) + 8L) % 8L);
        } else {
            /* No active path or goal: keep camera steady and pitch level. */
            cam_goal_yaw = ctx->want_yaw;
            cam_goal_pitch = 0.0;
        }

        /* Multi-height body sweep + lane avoidance (jumps waist-high crates with
         * headroom instead of stalling or veering 90 degrees). */
        if (ctx->clear_timer_s > 0.0) {
            ctx->clear_timer_s -= dt;
            if (ctx->clear_timer_s < 0.0) ctx->clear_timer_s = 0.0;
        }
        if (map && *out_move_dir >= 0 && ctx->nav_escape_s <= 0.0) {
            double reach = 6.0 + hspd * 0.16;
            if (reach > 18.0) reach = 18.0;
            double want_yaw_nav = have_steer ? steer_yaw
                                             : (ctx->want_yaw - (double)(*out_move_dir) * (KN_PI / 4.0));
            int lane_hop = 0;
            int chosen = kn_nav_pick_lane(map, self->x, self->y, self->z,
                                          self->vx, self->vz,
                                          ctx->want_yaw, want_yaw_nav,
                                          reach, self->on_ground,
                                          ctx->self_sid, &lane_hop);
            if (chosen >= 0) {
                if (lane_hop) jump = 1;
                if (ctx->clear_active && ctx->clear_timer_s <= 0.0 &&
                    chosen == kn_nav_move_code(ctx->want_yaw, want_yaw_nav)) {
                    ctx->clear_active = 0;
                }
                if (!ctx->clear_active || lane_hop) {
                    *out_move_dir = chosen;
                } else {
                    *out_move_dir = ctx->clear_move_dir;
                }
            } else {
                /* Boxed in at body sweep level: run 8-way max-clearance escape scan
                 * at eye & knee height so bots never ping-pong 3 <-> 7. */
                double self_knee[3] = {self->x, self->y + 3.5, self->z};
                int best_d = (*out_move_dir + ctx->clear_sign * 2 + 8) % 8;
                double best_clear = -1.0;
                for (int d = 0; d < 8; d++) {
                    double d_ang = ctx->want_yaw - (double)(d) * (KN_PI / 4.0);
                    double dvec[3] = {-sin(d_ang), 0.0, -cos(d_ang)};
                    double e_cl = kn_map_ray_distance(map, self_eye, dvec, 45.0);
                    double k_cl = kn_map_ray_distance(map, self_knee, dvec, 45.0);
                    double score = (e_cl < k_cl) ? e_cl : k_cl;
                    if (score > best_clear) {
                        best_clear = score;
                        best_d = d;
                    }
                }
                ctx->clear_move_dir = best_d;
                ctx->clear_timer_s = KN_CLEAR_MIN_S;
                ctx->clear_active = 1;
                *out_move_dir = best_d;
                cam_goal_yaw = wrap_pi(ctx->want_yaw - (double)(best_d) * (KN_PI / 4.0));
                if (best_clear < 12.0) jump = 1;
                ctx->patrol_valid = 0;
                ctx->nav_path_len = 0;
            }
        }
        if (*out_move_dir < 0) *out_move_dir = 0;
    }

    /* Apply critically-damped smooth camera controller (zero raw neural jitter).
     * Reaction delay gates crisp combat aim slew (and trigger pull) via `engaged`,
     * never obs[25]. Calm smooth patrol gains run during exploration or reaction delay. */
    double yaw_err_cam = wrap_pi(cam_goal_yaw - ctx->want_yaw);
    double pitch_err_cam = cam_goal_pitch - ctx->want_pitch;
    double step_yaw = 0.0;
    double step_pitch = 0.0;
    if (engaged) {
        step_yaw = kn_cam_step_axis(yaw_err_cam, &ctx->yaw_vel, &ctx->yaw_acc,
                                    KN_CAM_COMBAT_OMEGA_Y, KN_CAM_COMBAT_MAX_VEL_Y,
                                    KN_CAM_COMBAT_MAX_ACC_Y, KN_CAM_COMBAT_MAX_JERK_Y, dt);
        step_pitch = kn_cam_step_axis(pitch_err_cam, &ctx->pitch_vel, &ctx->pitch_acc,
                                      KN_CAM_COMBAT_OMEGA_P, KN_CAM_COMBAT_MAX_VEL_P,
                                      KN_CAM_COMBAT_MAX_ACC_P, KN_CAM_COMBAT_MAX_JERK_P, dt);
        ctx->want_yaw = wrap_pi(ctx->want_yaw + step_yaw);
        ctx->want_pitch = clamp_d(ctx->want_pitch + step_pitch, -KN_MAX_PITCH, KN_MAX_PITCH);
    } else {
        step_yaw = kn_cam_step_axis(yaw_err_cam, &ctx->yaw_vel, &ctx->yaw_acc,
                                    KN_CAM_EXPLORE_OMEGA_Y, KN_CAM_EXPLORE_MAX_VEL_Y,
                                    KN_CAM_EXPLORE_MAX_ACC_Y, KN_CAM_EXPLORE_MAX_JERK_Y, dt);
        step_pitch = kn_cam_step_axis(pitch_err_cam, &ctx->pitch_vel, &ctx->pitch_acc,
                                      KN_CAM_EXPLORE_OMEGA_P, KN_CAM_EXPLORE_MAX_VEL_P,
                                      KN_CAM_EXPLORE_MAX_ACC_P, KN_CAM_EXPLORE_MAX_JERK_P, dt);
        ctx->want_yaw = wrap_pi(ctx->want_yaw + step_yaw);
        ctx->want_pitch = clamp_d(ctx->want_pitch + step_pitch, -KN_EXPLORE_MAX_PITCH, KN_EXPLORE_MAX_PITCH);
    }

    /* Air-strafe velocity steering while airborne: press LEFT/RIGHT when yaw
     * turns into the desired move corner to preserve and build slidehop speed. */
    if (self && !self->on_ground && !engaged && *out_move_dir >= 0) {
        double want_move_yaw = (ctx->nav_path_idx < ctx->nav_path_len)
                                   ? atan2(-(ctx->nav_path[ctx->nav_path_idx][0] - self->x),
                                           -(ctx->nav_path[ctx->nav_path_idx][2] - self->z))
                                   : (ctx->want_yaw - (double)(*out_move_dir) * (KN_PI / 4.0));
        *out_move_dir = kn_nav_air_strafe_dir(self->vx, self->vz,
                                              ctx->want_yaw, ctx->prev_look_yaw,
                                              want_move_yaw, *out_move_dir);
    }
    ctx->prev_look_yaw = ctx->want_yaw;

    /* HARD LOS & CONE FIRE GATE evaluated against the final smoothed crosshair angles. */
    int shoot = 0;
    int ads = 0;
    const char *ads_reason = "no_target";
    int ads_debug_env = 0;
    {
        const char *dbg = getenv("KN_POLICY_ADS_DEBUG");
        if (dbg && dbg[0] != '\0' && dbg[0] != '0') ads_debug_env = 1;
    }

    if (engaged && self) {
        double self_eye_y = self->y + (self->crouching ? (double)KN_CROUCH_EYE_HEIGHT
                                                       : (double)KN_EYE_HEIGHT);
        double dx = target_aim_pt[0] - self->x;
        double dz = target_aim_pt[2] - self->z;
        double horiz = hypot(dx, dz);
        double tyaw = atan2(-dx, -dz);
        double tpitch = horiz > 1e-6 ? atan2(target_aim_pt[1] - self_eye_y, horiz) : 0.0;
        tpitch = clamp_d(tpitch, -KN_MAX_PITCH, KN_MAX_PITCH);
        double yaw_err = fabs(wrap_pi(tyaw - ctx->want_yaw));
        double pitch_err = fabs(wrap_pi(tpitch - ctx->want_pitch));
        double dist_gate = (horiz > 1.0) ? atan2(2.45 * 1.08, horiz) : KN_AIM_FIRE_GATE_RAD;
        if (dist_gate < 0.042) dist_gate = 0.042;
        if (dist_gate > KN_AIM_FIRE_GATE_RAD) dist_gate = KN_AIM_FIRE_GATE_RAD;
        if (!dec.reload && enemy->alive &&
            ((dec.fire && yaw_err < dist_gate && pitch_err < dist_gate * 1.45) ||
             (yaw_err < dist_gate * 0.90 && pitch_err < dist_gate * 1.25))) {
            shoot = 1;
        }
        /* Pulse semi-auto/bolt weapons (Sniper, Pistol, Revolver, Shotgun, Semi-Auto,
         * Deagle, Crossbow) using elapsed time so tick rate changes never deadlock firing. */
        if (shoot && self) {
            int w = self->weapon;
            if (w == 0 || w == 2 || w == 4 || w == 5 || w == 7 || w == 10 || w == 13) {
                shoot = (ctx->semi_fire_timer_s < 0.033) ? 1 : 0;
                ctx->semi_fire_timer_s += dt;
                if (ctx->semi_fire_timer_s >= 0.066) {
                    ctx->semi_fire_timer_s = 0.0;
                }
            } else {
                ctx->semi_fire_timer_s = 0.0;
            }
        } else {
            ctx->semi_fire_timer_s = 0.0;
        }
    } else {
        ctx->semi_fire_timer_s = 0.0;
    }

    /* ADS gate: raise sights whenever a visible living enemy is in front of the
     * bot within weapon range, even before reaction latency finishes or between
     * shots. Respects per-weapon sight capability, releases on target loss,
     * target switch, reload, close-range hip-fire, or high-speed sprint. */
    ctx->ads_ticks_total++;
    if (!self || !enemy || !enemy->alive || self->hp <= 0.0) {
        ctx->ads_target_sid = -1;
        ctx->ads_blk_no_target++;
        ads_reason = "no_target";
    } else if (!has_visible_enemy) {
        ctx->ads_target_sid = -1;
        ctx->ads_blk_no_los++;
        ads_reason = "no_los";
    } else if (!kn_policy_weapon_can_ads(self->weapon)) {
        ctx->ads_target_sid = -1;
        ctx->ads_blk_weapon++;
        ads_reason = "weapon";
    } else if (dec.reload) {
        ctx->ads_target_sid = -1;
        ctx->ads_blk_reload++;
        ads_reason = "reload";
    } else {
        double self_eye_y = self->y + (self->crouching ? (double)KN_CROUCH_EYE_HEIGHT
                                                       : (double)KN_EYE_HEIGHT);
        double dx = target_aim_pt[0] - self->x;
        double dz = target_aim_pt[2] - self->z;
        double horiz = hypot(dx, dz);
        double tyaw = atan2(-dx, -dz);
        double tpitch = horiz > 1e-6 ? atan2(target_aim_pt[1] - self_eye_y, horiz) : 0.0;
        tpitch = clamp_d(tpitch, -KN_MAX_PITCH, KN_MAX_PITCH);
        double yaw_err = fabs(wrap_pi(tyaw - ctx->want_yaw));
        double pitch_err = fabs(wrap_pi(tpitch - ctx->want_pitch));

        int same_target = (ctx->last_ads && ctx->ads_target_sid == enemy->sid);
        double max_yaw = same_target ? KN_ADS_HOLD_YAW_RAD : KN_ADS_ACQUIRE_YAW_RAD;
        double max_pitch = same_target ? KN_ADS_HOLD_PITCH_RAD : KN_ADS_ACQUIRE_PITCH_RAD;
        double min_dist = kn_weapon_ads_min_dist(self->weapon);
        double max_range = (double)kn_weapon_range_for_id(self->weapon);
        if (max_range > 450.0) max_range = 450.0;
        if (max_range < 95.0) max_range = 95.0;

        if (horiz < min_dist) {
            ctx->ads_target_sid = -1;
            ctx->ads_blk_close++;
            ads_reason = "close";
        } else if (horiz > max_range) {
            ctx->ads_target_sid = -1;
            ctx->ads_blk_far++;
            ads_reason = "far";
        } else if (yaw_err >= max_yaw || pitch_err >= max_pitch) {
            ctx->ads_target_sid = -1;
            ctx->ads_blk_angle++;
            ads_reason = "angle";
        } else if (!shoot && hspd > KN_ADS_MAX_HSPD) {
            ctx->ads_target_sid = -1;
            ctx->ads_blk_move++;
            ads_reason = "move";
        } else {
            /* Switching to a different target releases for 1 tick before re-ADS. */
            if (ctx->ads_target_sid >= 0 && ctx->ads_target_sid != enemy->sid) {
                ctx->ads_target_sid = enemy->sid;
                ads = 0;
                ads_reason = "switch";
            } else {
                ctx->ads_target_sid = enemy->sid;
                ads = 1;
                ctx->ads_on_ticks++;
                ads_reason = "on";
            }
        }
    }

    /* Real Krunker Slidehopping during traversal and combat peeks:
     * Guarded by headroom and multi-height body sweep rather than a single
     * eye-height ray or ads == 0, keeping combat aim tracking active. */
    if (self && *out_move_dir >= 0 && ctx->nav_escape_s <= 0.0) {
        double fwd_clear = 45.0;
        double room = 24.0;
        int sweep_ok = 1;
        if (map) {
            double orig[3] = {
                self->x,
                self->y + (self->crouching ? (double)KN_CROUCH_EYE_HEIGHT : (double)KN_EYE_HEIGHT),
                self->z,
            };
            double move_ang = ctx->want_yaw - (double)(*out_move_dir) * (KN_PI / 4.0);
            double mdir[3] = {-sin(move_ang), 0.0, -cos(move_ang)};
            fwd_clear = kn_map_ray_distance(map, orig, mdir, 45.0);
            room = kn_nav_headroom(map, self->x, self->y, self->z, 24.0);
            if (room < KN_NAV_HOP_HEADROOM) {
                sweep_ok = 0;
            } else {
                double low_top = 0.0, end_y = self->y;
                double reach = (hspd * 0.30 > 12.0) ? hspd * 0.30 : 12.0;
                if (reach > 26.0) reach = 26.0;
                int sw = kn_nav_body_sweep(map, self->x, self->y, self->z,
                                           mdir[0], mdir[2], reach,
                                           KN_NAV_STEP + 3.0, &low_top, &end_y);
                if (sw == KN_SWEEP_BLOCKED || sw == KN_SWEEP_EDGE) {
                    sweep_ok = 0;
                }
            }
        }
        /* Suppress slidehop right before sharp route corners (> 30 deg, BM_CORNER_COS=0.866). */
        if (sweep_ok && !engaged && ctx->nav_path_idx + 1 < ctx->nav_path_len) {
            const double *cur_wp = ctx->nav_path[ctx->nav_path_idx];
            const double *nxt_wp = ctx->nav_path[ctx->nav_path_idx + 1];
            double dx1 = cur_wp[0] - self->x;
            double dz1 = cur_wp[2] - self->z;
            double dx2 = nxt_wp[0] - cur_wp[0];
            double dz2 = nxt_wp[2] - cur_wp[2];
            double corner_dist = sqrt(dx1 * dx1 + dz1 * dz1);
            if (corner_dist < hspd * 0.35 + 10.0 &&
                !kn_nav_corner_aligned(dx1, dz1, dx2, dz2)) {
                sweep_ok = 0;
            }
        }
        if (sweep_ok && fwd_clear > KN_SLIDEHOP_CLEAR_DIST) {
            if (self->on_ground) {
                /* Brief crouch right on landing to trigger slide boost, then jump. */
                if (hspd > 20.0 && ctx->ground_time < 0.09) {
                    crouch = 1;
                    jump = 0;
                } else {
                    crouch = 0;
                    jump = 1;
                }
            } else {
                /* Release crouch while rising so canSlide recovers; hold while falling
                 * into a slide landing (matches KrunkNative bot_move.c). */
                if (self->vy > 0.0) {
                    crouch = 0;
                } else if (self->vy < -15.0 || (ctx->air_time > 0.14 && hspd > 15.0)) {
                    crouch = 1;
                } else {
                    crouch = 0;
                }
            }
        }
    } else if (engaged && self && dec.crouch && hspd > 15.0) {
        crouch = 1;
    }

    /* 1-frame landing jump-key release/re-press (matches KrunkNative bot_move.c):
     * tryJump requires the key up between jumps. */
    if (self && self->on_ground && jump && ctx->did_jump) {
        jump = 0;
    }
    ctx->did_jump = jump;

    /* Final hard safety invariants: never shoot without engaged reaction gate;
     * never ADS without a visible enemy and a weapon that supports sights. */
    if (!engaged) {
        shoot = 0;
    }
    if (!has_visible_enemy || !self || !kn_policy_weapon_can_ads(self->weapon)) {
        ads = 0;
    }

    *out_yaw_milli = ctx->want_yaw * 1000.0;
    *out_pitch_milli = ctx->want_pitch * 1000.0;
    *out_shoot = shoot;
    *out_reload = dec.reload ? 1 : 0;
    ctx->last_jump = jump;
    ctx->last_crouch = crouch;
    ctx->last_ads = ads;
    ctx->last_ads_reason = ads_reason;

    if (ads_debug_env && ((ctx->inferences % 60) == 0 || ctx->inferences == 1)) {
        fprintf(stderr,
                "[kn_policy] ads_dbg n=%llu reason=%s on=%llu/%llu "
                "blk=(no_tgt=%llu no_los=%llu wep=%llu rel=%llu close=%llu far=%llu ang=%llu mov=%llu) "
                "vis=%d eng=%d wep=%d hspd=%.1f\n",
                (unsigned long long)ctx->inferences, ads_reason,
                (unsigned long long)ctx->ads_on_ticks,
                (unsigned long long)ctx->ads_ticks_total,
                (unsigned long long)ctx->ads_blk_no_target,
                (unsigned long long)ctx->ads_blk_no_los,
                (unsigned long long)ctx->ads_blk_weapon,
                (unsigned long long)ctx->ads_blk_reload,
                (unsigned long long)ctx->ads_blk_close,
                (unsigned long long)ctx->ads_blk_far,
                (unsigned long long)ctx->ads_blk_angle,
                (unsigned long long)ctx->ads_blk_move,
                has_visible_enemy, engaged, self ? (int)self->weapon : -1, hspd);
        fflush(stderr);
    }

    if (ctx->inferences == 1 || (ctx->inferences % 300) == 0) {
        fprintf(stderr,
                "[kn_policy] mlp_tick n=%llu sha256=%.16s reloads=%llu "
                "map=%d boxes=%d nav=%d vis=%d eng=%d shoot=%d ads=%d ads_blk=%s ads_on=%llu/%llu "
                "wep=%d jump=%d crouch=%d hspd=%.1f "
                "squad=(role=%s beh=%s focus=%d trade=%d zw=1) "
                "mlp=(dyaw=%.3f dpitch=%.3f mz=%.2f mx=%.2f fire=%u)\n",
                (unsigned long long)ctx->inferences, g_weights_sha256,
                (unsigned long long)g_weights_reloads,
                ctx->loaded_map_index, map ? map->count : 0,
                map ? kn_map_nav_node_count(map) : 0,
                has_visible_enemy, engaged, shoot, ads, ads_reason,
                (unsigned long long)ctx->ads_on_ticks,
                (unsigned long long)ctx->ads_ticks_total,
                self ? (int)self->weapon : -1, jump, crouch, hspd,
                kn_squad_role_name(ctx->last_squad_dec.role),
                kn_squad_behaviour_name(ctx->last_squad_dec.behaviour),
                (int)ctx->last_squad_dec.focus_sid,
                (int)ctx->last_squad_dec.trade_target_sid,
                (double)dec.yaw_delta, (double)dec.pitch_delta,
                (double)dec.move_z, (double)dec.move_x, (unsigned)dec.fire);
        fflush(stderr);
    }
    return 0;
}

int kn_policy_input(double dt_ms, double *out_pitch_milli, double *out_yaw_milli,
                    int *out_move_dir, int *out_shoot, int *out_reload) {
    return kn_policy_ctx_input(&g_default_ctx, dt_ms, out_pitch_milli, out_yaw_milli,
                               out_move_dir, out_shoot, out_reload);
}

/* ------------------------------------------------------------------ */
/* Self test                                                           */
/* ------------------------------------------------------------------ */

int kn_policy_selftest(const char *weights_path) {
    if (kn_policy_init(weights_path) != 0) {
        fprintf(stderr, "kn_policy: init failed (%s)\n", weights_path ? weights_path : "(null)");
        return 1;
    }
    printf("kn_policy: core version %s\n", kr_bot_core_version());

    kn_policy_peer_t self;
    memset(&self, 0, sizeof(self));
    self.sid = 1;
    self.x = 0.0;
    self.y = 0.0;
    self.z = 0.0;
    self.vx = 10.0;
    self.vy = 0.0;
    self.vz = 0.0;
    self.yaw = 0.0;
    self.pitch = 0.0;
    self.hp = 100.0;
    self.max_hp = 100.0;
    self.alive = 1;
    self.is_self = 1;
    self.on_ground = 1;
    snprintf(self.socket_id, sizeof(self.socket_id), "%s", "self");

    kn_policy_peer_t foe;
    memset(&foe, 0, sizeof(foe));
    foe.sid = 2;
    foe.x = 30.0;
    foe.y = 0.0;
    foe.z = 60.0;
    foe.vx = -5.0;
    foe.vy = 0.0;
    foe.vz = 0.0;
    foe.yaw = 3.0;
    foe.pitch = 0.0;
    foe.hp = 70.0;
    foe.max_hp = 100.0;
    foe.alive = 1;
    foe.on_ground = 1;
    snprintf(foe.socket_id, sizeof(foe.socket_id), "%s", "foe");

    kn_policy_update_peer(&self);
    kn_policy_update_peer(&foe);
    kn_policy_set_self_sid(1);

    /* Verify map_index -> official map JSON load, real LOS blocking behind cover,
     * rays_8 hit distance, real HP update, and weapon slot observation. */
    if (kn_policy_set_map_index(0) != 0 || kn_policy_map_box_count() <= 0) {
        fprintf(stderr, "kn_policy: failed to load official map_index=0\n");
        kn_policy_shutdown();
        return 1;
    }
    const kn_map_t *map = ctx_active_map(&g_default_ctx);
    printf("kn_policy: loaded map_index=0 (%s) boxes=%d\n", map->name, map->count);

    /* Pick a substantial solid wall box from Burg and place self + foe on opposite sides. */
    const kn_map_box_t *wall = NULL;
    for (int i = 0; i < map->count; i++) {
        const kn_map_box_t *b = &map->boxes[i];
        double dx = b->max_x - b->min_x;
        double dy = b->max_y - b->min_y;
        double dz = b->max_z - b->min_z;
        if (dy >= 12.0 && dx >= 4.0 && dx <= 60.0 && dz >= 10.0) {
            wall = b;
            break;
        }
    }
    if (!wall) {
        fprintf(stderr, "kn_policy: no suitable wall collider found in Burg\n");
        kn_policy_shutdown();
        return 1;
    }
    double mid_z = 0.5 * (wall->min_z + wall->max_z);
    double base_y = wall->min_y;
    self.x = wall->min_x - 8.0;
    self.y = base_y;
    self.z = mid_z;
    self.yaw = -3.14159265358979323846 / 2.0; /* facing +X into the wall */
    self.weapon = 2;
    self.hp = 65.0;
    foe.x = wall->max_x + 8.0;
    foe.y = base_y;
    foe.z = mid_z;
    foe.hp = 45.0;
    kn_policy_update_peer(&self);
    kn_policy_update_peer(&foe);

    float obs_blocked[KR_BOT_OBS_DIM];
    g_default_ctx.last_dt_s = 0.05;
    /* Verify open-air LOS caching and reset before selftest check. */
    g_default_ctx.los_cache_valid = 0;
    build_obs(&g_default_ctx, peer_by_sid(&g_default_ctx, 1), peer_by_sid(&g_default_ctx, 2),
              obs_blocked);
    if (obs_blocked[25] != 0.0f) {
        fprintf(stderr, "kn_policy: expected enemy_los=0 behind wall, got %.2f\n", obs_blocked[25]);
        kn_policy_shutdown();
        return 1;
    }
    if (obs_blocked[17] != 0.0f) {
        fprintf(stderr, "kn_policy: expected has_enemy=0 behind wall, got %.2f\n", obs_blocked[17]);
        kn_policy_shutdown();
        return 1;
    }
    /*
     * The forward ray must stop at the wall: self stands 8 units in front of
     * the wall face and KN_RAY_MAX_DIST is 25 (kr-server RAY_PROBE_MAX_DIST),
     * so ray_0 must be 8/25 = 0.32.
     */
    float want_ray0 = (float)(8.0 / KN_RAY_MAX_DIST);
    if (fabsf(obs_blocked[29] - want_ray0) > 0.02f) {
        fprintf(stderr, "kn_policy: expected forward ray_0 %.3f into wall, got %.3f\n", want_ray0,
                obs_blocked[29]);
        kn_policy_shutdown();
        return 1;
    }
    printf("kn_policy: cover LOS test PASS (enemy_los=%.0f ray0=%.3f self_hp=%.2f wep=%.3f)\n",
           obs_blocked[25], obs_blocked[29], obs_blocked[12], obs_blocked[37]);

    /*
     * Open air above map geometry must report clear LOS (enemy_los=1), but the
     * reaction gate holds the perception for a sampled delay (150..420 ms)
     * before the policy is allowed to see the target, exactly as in the
     * training rollout collector.
     */
    self.y = 500.0;
    foe.y = 500.0;
    kn_policy_update_peer(&self);
    kn_policy_update_peer(&foe);
    float obs_clear[KR_BOT_OBS_DIM];
    int reacted = 0;
    int ticks = 0;
    for (int i = 0; i < 40; i++) {
        g_default_ctx.last_dt_s = 0.05;
        g_default_ctx.los_cache_valid = 0;
        build_obs(&g_default_ctx, peer_by_sid(&g_default_ctx, 1), peer_by_sid(&g_default_ctx, 2),
                  obs_clear);
        ticks = i + 1;
        if (obs_clear[17] == 1.0f && obs_clear[25] == 1.0f) {
            reacted = 1;
            break;
        }
    }
    if (!reacted || obs_clear[25] != 1.0f || obs_clear[17] != 1.0f) {
        fprintf(stderr, "kn_policy: expected enemy_los=1 in open air after the reaction delay, got %.2f/%.2f\n",
                obs_clear[25], obs_clear[17]);
        kn_policy_shutdown();
        return 1;
    }
    /* The HP / weapon observations only carry the enemy HP once perceived. */
    if (fabsf(obs_clear[28] - 0.45f) > 0.01f || fabsf(obs_clear[12] - 0.65f) > 0.01f ||
        fabsf(obs_clear[37] - (2.0f / 15.0f)) > 0.01f) {
        fprintf(stderr, "kn_policy: hp/weapon obs mismatch (self_hp=%.2f foe_hp=%.2f wep=%.3f)\n",
                obs_clear[12], obs_clear[28], obs_clear[37]);
        kn_policy_shutdown();
        return 1;
    }
    printf("kn_policy: open-air LOS test PASS (enemy_los=%.0f has_enemy=%.0f after %d ticks, drew %.0f ms)\n",
           obs_clear[25], obs_clear[17], ticks, g_default_ctx.react.last_drawn_delay_s * 1000.0);
    printf("kn_policy: hp/weapon obs test PASS (self_hp=%.2f foe_hp=%.2f wep=%.3f)\n",
           obs_clear[12], obs_clear[28], obs_clear[37]);

    /* Verify two independent re-entrant contexts sharing one immutable map + weights. */
    kn_policy_ctx_t *c1 = kn_policy_ctx_create();
    kn_policy_ctx_t *c2 = kn_policy_ctx_create();
    if (!c1 || !c2 || kn_policy_ctx_init(c1, weights_path) != 0 ||
        kn_policy_ctx_init(c2, weights_path) != 0) {
        fprintf(stderr, "kn_policy: failed to create/init re-entrant contexts\n");
        kn_policy_ctx_destroy(c1);
        kn_policy_ctx_destroy(c2);
        kn_policy_shutdown();
        return 1;
    }
    kn_policy_ctx_set_shared_map(c1, map, 0);
    kn_policy_ctx_set_shared_map(c2, map, 0);
    kn_policy_ctx_update_peer(c1, &self);
    kn_policy_ctx_set_self_sid(c1, 1);
    kn_policy_ctx_update_peer(c2, &foe);
    kn_policy_ctx_set_self_sid(c2, 2);
    double p1 = 0.0, y1 = 0.0, p2 = 0.0, y2 = 0.0;
    int m1 = -1, s1 = 0, r1 = 0, m2 = -1, s2 = 0, r2 = 0;
    if (kn_policy_ctx_input(c1, 50.0, &p1, &y1, &m1, &s1, &r1) != 0 ||
        kn_policy_ctx_input(c2, 50.0, &p2, &y2, &m2, &s2, &r2) != 0 ||
        kn_policy_ctx_inference_count(c1) != 1 || kn_policy_ctx_inference_count(c2) != 1) {
        fprintf(stderr, "kn_policy: re-entrant context inference failed\n");
        kn_policy_ctx_destroy(c1);
        kn_policy_ctx_destroy(c2);
        kn_policy_shutdown();
        return 1;
    }
    kn_policy_ctx_destroy(c1);
    kn_policy_ctx_destroy(c2);
    if (!kn_policy_ready()) {
        fprintf(stderr, "kn_policy: destroying child ctx shut down shared weights\n");
        kn_policy_shutdown();
        return 1;
    }
    printf("kn_policy: re-entrant multi-ctx shared map/weights test PASS\n");

    /* Verify KrunkNative nav parity helpers (sweep, headroom, string-pull, air-strafe). */
    {
        kn_map_box_t tboxes[4];
        memset(tboxes, 0, sizeof(tboxes));
        /* Floor: [-50, 50] x [-2, 0] x [-50, 50] */
        tboxes[0].min_x = -50.0; tboxes[0].max_x = 50.0;
        tboxes[0].min_y = -2.0;  tboxes[0].max_y = 0.0;
        tboxes[0].min_z = -50.0; tboxes[0].max_z = 50.0;
        /* Waist-high crate at z in [-12, -8], height 6.0 (jumpable <= 8.5) */
        tboxes[1].min_x = -5.0;  tboxes[1].max_x = 5.0;
        tboxes[1].min_y = 0.0;   tboxes[1].max_y = 6.0;
        tboxes[1].min_z = -12.0; tboxes[1].max_z = -8.0;
        /* Tall wall at x in [12, 16], height 16.0 (un-hoppable > 8.5) */
        tboxes[2].min_x = 12.0;  tboxes[2].max_x = 16.0;
        tboxes[2].min_y = 0.0;   tboxes[2].max_y = 16.0;
        tboxes[2].min_z = -15.0; tboxes[2].max_z = 15.0;
        /* Low ceiling beam at z in [10, 14], bottom at y = 14.0 (< HOP_HEADROOM 18) */
        tboxes[3].min_x = -5.0;  tboxes[3].max_x = 5.0;
        tboxes[3].min_y = 14.0;  tboxes[3].max_y = 20.0;
        tboxes[3].min_z = 10.0;  tboxes[3].max_z = 14.0;

        kn_map_t tmap;
        memset(&tmap, 0, sizeof(tmap));
        tmap.boxes = tboxes;
        tmap.count = 4;

        double low_top = 0.0, end_y = 0.0;
        int sw_crate = kn_nav_body_sweep(&tmap, 0.0, 0.0, 0.0, 0.0, -1.0, 14.0, 6.5,
                                         &low_top, &end_y);
        int sw_wall = kn_nav_body_sweep(&tmap, 0.0, 0.0, 0.0, 1.0, 0.0, 18.0, 6.5,
                                        &low_top, &end_y);
        int sw_clear = kn_nav_body_sweep(&tmap, -20.0, 0.0, 0.0, 0.0, -1.0, 18.0, 6.5,
                                         &low_top, &end_y);
        double room_beam = kn_nav_headroom(&tmap, 0.0, 0.0, 12.0, 24.0);
        int lane_hop = 0;
        int lane = kn_nav_pick_lane(&tmap, 0.0, 0.0, 0.0, 0.0, -25.0,
                                    0.0, 0.0, 14.0, 1, 0, &lane_hop);
        if (sw_crate != KN_SWEEP_LOW_OBSTACLE || fabs(low_top - 6.0) > 0.1 ||
            sw_wall != KN_SWEEP_BLOCKED || sw_clear != KN_SWEEP_CLEAR ||
            room_beam >= KN_NAV_HOP_HEADROOM || lane != 0 || lane_hop != 1) {
            fprintf(stderr, "kn_policy: nav parity sweep test failed (crate=%d top=%.1f wall=%d clear=%d room=%.1f lane=%d hop=%d)\n",
                    sw_crate, low_top, sw_wall, sw_clear, room_beam, lane, lane_hop);
            kn_policy_shutdown();
            return 1;
        }
        /* Air-strafe right turn (yaw decreasing 0 -> -0.1) and left turn (0 -> +0.1). */
        int as_r = kn_nav_air_strafe_dir(0.0, -35.0, -0.1, 0.0, -KN_NAV_PI * 0.5, 0);
        int as_l = kn_nav_air_strafe_dir(0.0, -35.0, 0.1, 0.0, KN_NAV_PI * 0.5, 0);
        if (as_r != 2 || as_l != 6) {
            fprintf(stderr, "kn_policy: nav parity air-strafe test failed (r=%d l=%d)\n", as_r, as_l);
            kn_policy_shutdown();
            return 1;
        }
        /* String-pulling cuts straight across open floor to wp[2]. */
        double path[3][3] = {
            {-20.0, 0.0, -10.0},
            {-22.0, 0.0, -20.0},
            {-20.0, 0.0, -30.0},
        };
        int pulled = kn_nav_string_pull_idx(&tmap, -20.0, 0.0, 0.0, path, 3, 0, 4);
        if (pulled != 2) {
            fprintf(stderr, "kn_policy: nav parity string-pull test failed (pulled=%d)\n", pulled);
            kn_policy_shutdown();
            return 1;
        }
        printf("kn_policy: nav parity test PASS (crate_hop=%d wall=%d room=%.1f air_strafe=%d/%d pull=%d)\n",
               lane_hop, sw_wall, room_beam, as_r, as_l, pulled);
    }

    /* ADS gate self-tests:
     * 1. AK (1) mid-range moving target (horiz=30, hspd=30) -> ADS on.
     * 2. Akimbo Uzi (9) same setup -> ADS off (reason="weapon").
     * 3. Combat Knife (12) same setup -> ADS off (reason="weapon").
     * 4. AK (1) close-range target (horiz=5) -> ADS off (reason="close").
     * 5. AK (1) fast sprint (hspd=220) -> ADS off (reason="move").
     * 6. No enemy -> ADS off (reason="no_target"). */
    {
        kn_policy_ctx_t *ac = kn_policy_ctx_create();
        if (!ac || kn_policy_ctx_init(ac, weights_path) != 0) {
            fprintf(stderr, "kn_policy: ads test ctx init failed\n");
            kn_policy_ctx_destroy(ac);
            kn_policy_shutdown();
            return 1;
        }
        kn_policy_peer_t a_self, a_foe;
        memset(&a_self, 0, sizeof(a_self));
        memset(&a_foe, 0, sizeof(a_foe));
        a_self.sid = 1; a_self.hp = 100.0; a_self.max_hp = 100.0;
        a_self.weapon = 1; a_self.on_ground = 1; a_self.alive = 1;
        a_self.is_self = 1; a_self.seen = 1; a_self.vx = 30.0;
        a_foe.sid = 2; a_foe.z = -30.0; a_foe.hp = 100.0; a_foe.max_hp = 100.0;
        a_foe.weapon = 1; a_foe.on_ground = 1; a_foe.alive = 1; a_foe.seen = 1;

        double ap = 0.0, ay = 0.0;
        int am = -1, as = 0, ar = 0;

        /* 1. AK mid-range moving target */
        kn_policy_ctx_reset_peers(ac);
        kn_policy_ctx_update_peer(ac, &a_self);
        kn_policy_ctx_update_peer(ac, &a_foe);
        kn_policy_ctx_set_self_sid(ac, 1);
        int ok1 = (kn_policy_ctx_input(ac, 16.67, &ap, &ay, &am, &as, &ar) == 0 &&
                   kn_policy_ctx_last_ads(ac) == 1);

        /* 2. Akimbo Uzi (noAim=true) */
        a_self.weapon = 9;
        kn_policy_ctx_update_peer(ac, &a_self);
        int ok2 = (kn_policy_ctx_input(ac, 16.67, &ap, &ay, &am, &as, &ar) == 0 &&
                   kn_policy_ctx_last_ads(ac) == 0 &&
                   strcmp(kn_policy_ctx_last_ads_reason(ac), "weapon") == 0);

        /* 3. Combat Knife (melee) */
        a_self.weapon = 12;
        kn_policy_ctx_update_peer(ac, &a_self);
        int ok3 = (kn_policy_ctx_input(ac, 16.67, &ap, &ay, &am, &as, &ar) == 0 &&
                   kn_policy_ctx_last_ads(ac) == 0 &&
                   strcmp(kn_policy_ctx_last_ads_reason(ac), "weapon") == 0);

        /* 4. AK very close range */
        a_self.weapon = 1; a_foe.z = -5.0;
        kn_policy_ctx_update_peer(ac, &a_self);
        kn_policy_ctx_update_peer(ac, &a_foe);
        int ok4 = (kn_policy_ctx_input(ac, 16.67, &ap, &ay, &am, &as, &ar) == 0 &&
                   kn_policy_ctx_last_ads(ac) == 0 &&
                   strcmp(kn_policy_ctx_last_ads_reason(ac), "close") == 0);

        /* 5. AK high-speed sprint without firing */
        a_foe.z = -30.0; a_self.vx = 220.0;
        kn_policy_ctx_update_peer(ac, &a_self);
        kn_policy_ctx_update_peer(ac, &a_foe);
        int ok5 = (kn_policy_ctx_input(ac, 16.67, &ap, &ay, &am, &as, &ar) == 0 &&
                   kn_policy_ctx_last_ads(ac) == 0 &&
                   strcmp(kn_policy_ctx_last_ads_reason(ac), "move") == 0);

        /* 6. Target lost */
        a_self.vx = 30.0; a_foe.alive = 0;
        kn_policy_ctx_update_peer(ac, &a_self);
        kn_policy_ctx_update_peer(ac, &a_foe);
        int ok6 = (kn_policy_ctx_input(ac, 16.67, &ap, &ay, &am, &as, &ar) == 0 &&
                   kn_policy_ctx_last_ads(ac) == 0 &&
                   strcmp(kn_policy_ctx_last_ads_reason(ac), "no_target") == 0);

        kn_policy_ctx_destroy(ac);
        if (!ok1 || !ok2 || !ok3 || !ok4 || !ok5 || !ok6) {
            fprintf(stderr, "kn_policy: ads gate test FAILED (ak=%d uzi=%d knife=%d close=%d move=%d lost=%d)\n",
                    ok1, ok2, ok3, ok4, ok5, ok6);
            kn_policy_shutdown();
            return 1;
        }
        printf("kn_policy: ads gate test PASS (ak=%d uzi=%d knife=%d close=%d move=%d lost=%d)\n",
               ok1, ok2, ok3, ok4, ok5, ok6);
    }

    double pitch_milli = 0.0, yaw_milli = 0.0;
    int move_dir = -1, shoot = 0, reload = 0;
    if (kn_policy_input(50.0, &pitch_milli, &yaw_milli, &move_dir, &shoot, &reload) != 0) {
        fprintf(stderr, "kn_policy: inference failed\n");
        kn_policy_shutdown();
        return 1;
    }
    printf("kn_policy: yaw=%.1f milli pitch=%.1f milli move_dir=%d shoot=%d reload=%d jump=%d crouch=%d\n",
           yaw_milli, pitch_milli, move_dir, shoot, reload, kn_policy_last_jump(),
           kn_policy_last_crouch());
    printf("kn_policy: inferences=%llu\n",
           (unsigned long long)kn_policy_inference_count());
    kn_policy_shutdown();
    printf("kn_policy: self-test OK\n");
    return 0;
}
