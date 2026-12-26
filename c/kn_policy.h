#ifndef KN_POLICY_H
#define KN_POLICY_H

/*
 * Policy seam for the krunker.io bot (c/kn_policy.c).
 *
 * The transport (c/kn_krunker.c) owns the socket, the shard writer and the
 * per-tick C2S "q" window. This module owns the DECISION: it keeps the peer
 * table, builds the canonical 48-dimensional KRBOT1 observation vector and
 * runs the shared Rust policy core (crates/kr_bot_core) to produce the
 * aim / move / fire / reload control values.
 *
 * All angles crossing this boundary are RADIANS. The transport converts to
 * milliradians on the wire (the shipped Format A "angles" argument carries
 * pitch*1000 and yaw*1000, krunker_link.c:3447).
 */

#include <stdint.h>

#include "kn_map_los.h"

#define KN_POLICY_MAX_PEERS 64
#define KN_POLICY_SOCKET_ID_LEN 64

/* Opaque per-bot policy context so multiple bot instances can coexist in one
 * process while sharing immutable map geometry and KRBOT1 weights. */
typedef struct kn_policy_ctx kn_policy_ctx_t;

/* One observed peer. Fed from the S2C "0" (add) and "k" (update) frames. */
typedef struct kn_policy_peer {
    int32_t sid;
    char socket_id[KN_POLICY_SOCKET_ID_LEN];
    double x;
    double y;
    double z;
    double vx;
    double vy;
    double vz;
    double yaw;   /* radians */
    double pitch; /* radians */
    double hp;
    double max_hp;
    int32_t weapon;    /* weapon slot index */
    int32_t on_ground; /* 0/1 */
    int32_t crouching; /* 0/1 */
    int32_t alive;     /* 0/1 */
    int32_t is_self;   /* 0/1 */
    int32_t seen;      /* 0/1: an update frame arrived for this peer */
    int32_t team;      /* 0 = FFA/unknown, >0 = team id */
} kn_policy_peer_t;

/* Load the KRBOT1 weights and initialise the shared Rust core. */
int kn_policy_init(const char *weights_path);

/* Release the policy core. */
void kn_policy_shutdown(void);

/* 1 when the core is initialised and the weights are loaded. */
int kn_policy_ready(void);

/* Forget every peer (a new round / a new lobby). */
void kn_policy_reset_peers(void);

/* Insert or update one peer. Returns 0 on success, -1 on a bad argument. */
int kn_policy_update_peer(const kn_policy_peer_t *peer);

/* Mark which sid is ours. */
void kn_policy_set_self_sid(int32_t sid);
int32_t kn_policy_self_sid(void);

/* Load the official map geometry for map_index (from S2C "init" arg[0]).
 * Maps map_index to <KN_MAP_DIR>/<NN>_*.json (default
 * /home/dev/src/KrunkNative/assets/maps/official). Returns 0 on success, -1 on error. */
int kn_policy_set_map_index(int map_index);
int kn_policy_map_box_count(void);

/*
 * The seam the transport calls once per input window.
 *
 * dt_ms is the window length in milliseconds.
 * out_pitch_milli / out_yaw_milli receive the ABSOLUTE view angles in
 * milliradians (the absolute form is what the shipped Format A uses for the
 * first frame of a window, krunker_link.c:3447).
 * out_move_dir receives the krunker 8-way move index
 * (0 = forward, 1 = forward-right, 2 = right, 3 = back-right,
 * 4 = back, 5 = back-left, 6 = left, 7 = forward-left, -1 = idle).
 * out_shoot / out_reload receive 0/1.
 *
 * Returns 0 when a decision was produced, -1 when the policy is not ready.
 */
int kn_policy_input(double dt_ms, double *out_pitch_milli, double *out_yaw_milli,
                    int *out_move_dir, int *out_shoot, int *out_reload);

/* The jump / crouch / ads bits of the last decision. */
int kn_policy_last_jump(void);
int kn_policy_last_crouch(void);
int kn_policy_last_ads(void);

/* Returns 1 if weapon_id has a scope or iron sights supporting ADS. */
int kn_policy_weapon_can_ads(int32_t weapon_id);

/* Number of successful inferences so far. */
uint64_t kn_policy_inference_count(void);

/* Self test: synthetic state, one inference, prints the decision. */
int kn_policy_selftest(const char *weights_path);

/* ------------------------------------------------------------------ */
/* Re-entrant multi-instance context API                               */
/* ------------------------------------------------------------------ */

kn_policy_ctx_t *kn_policy_ctx_create(void);
void kn_policy_ctx_destroy(kn_policy_ctx_t *ctx);

int kn_policy_ctx_init(kn_policy_ctx_t *ctx, const char *weights_path);
void kn_policy_ctx_shutdown(kn_policy_ctx_t *ctx);
int kn_policy_ctx_ready(const kn_policy_ctx_t *ctx);

void kn_policy_ctx_reset_peers(kn_policy_ctx_t *ctx);
int kn_policy_ctx_update_peer(kn_policy_ctx_t *ctx, const kn_policy_peer_t *peer);

void kn_policy_ctx_set_self_sid(kn_policy_ctx_t *ctx, int32_t sid);
int32_t kn_policy_ctx_self_sid(const kn_policy_ctx_t *ctx);

/* Load and own a map inside ctx. */
int kn_policy_ctx_set_map_index(kn_policy_ctx_t *ctx, int map_index);
/* Borrow an immutable map shared across multiple bot instances (caller retains
 * ownership and must keep it alive while any ctx references it). */
void kn_policy_ctx_set_shared_map(kn_policy_ctx_t *ctx, const kn_map_t *map, int map_index);
int kn_policy_ctx_map_box_count(const kn_policy_ctx_t *ctx);

int kn_policy_ctx_input(kn_policy_ctx_t *ctx, double dt_ms, double *out_pitch_milli,
                        double *out_yaw_milli, int *out_move_dir, int *out_shoot,
                        int *out_reload);
int kn_policy_ctx_last_jump(const kn_policy_ctx_t *ctx);
int kn_policy_ctx_last_crouch(const kn_policy_ctx_t *ctx);
int kn_policy_ctx_last_ads(const kn_policy_ctx_t *ctx);
const char *kn_policy_ctx_last_ads_reason(const kn_policy_ctx_t *ctx);
uint64_t kn_policy_ctx_inference_count(const kn_policy_ctx_t *ctx);

/* Raw per-tick bot observation before normalization (mirrors kr_bots::features::BotFeatures). */
typedef struct kn_bot_features {
    float self_pos[3];
    float self_vel[3];
    float self_speed;
    int on_ground;
    int crouching;
    float slide_timer;
    int can_slide;
    float ammo_ratio;
    float hp_ratio;
    int reload_active;
    float yaw;
    float pitch;
    int has_enemy;
    float enemy_rel_pos[3];
    float enemy_rel_vel[3];
    float enemy_dist;
    int enemy_los;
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
} kn_bot_features_t;

/* Canonical 48-float feature normalizer matching Rust kr_bots::features::build_feature_vector
 * and Python trainer.build_feature_vector bit-for-bit. */
void kn_policy_build_feature_vector(const kn_bot_features_t *f, float out[48]);

/* Build the stateful 48-float observation for ctx at step dt_ms (for parity tests / diagnostics). */
void kn_policy_ctx_build_obs(kn_policy_ctx_t *ctx, double dt_ms, float out[48]);

/* ------------------------------------------------------------------ */
/* Zero-Wallhack Squad Blackboard & Tactical Spine                     */
/* Modeled on KrunkNative shared/include/bot_squad.h / bot_squad.c.    */
/* Strictly enforces zero-wallhack: enemies with no real LOS from any  */
/* teammate AND no recent damage/kill event NEVER enter the board or   */
/* leak into observation / aim / navigation.                           */
/* ------------------------------------------------------------------ */

#define KN_SQUAD_MAX_CALLOUTS 16
#define KN_SQUAD_MAX_KILLS 16
#define KN_SQUAD_MAX_LOCKS 16
#define KN_SQUAD_MEMORY_S 5.0
#define KN_SQUAD_CALLOUT_FRESH_S 2.5
#define KN_SQUAD_FOCUS_FRESH_S 1.5
#define KN_SQUAD_TRADE_WINDOW_S 3.5
#define KN_SQUAD_LOCK_TTL_S 2.5
#define KN_SQUAD_OVEREXTEND_DIST 220.0
#define KN_SQUAD_FLANK_OFFSET 70.0
#define KN_SQUAD_LURK_RANGE 105.0
#define KN_SQUAD_SUPPORT_DIST 85.0

typedef enum kn_squad_role {
    KN_SQUAD_ROLE_POINT = 0,
    KN_SQUAD_ROLE_SUPPORT = 1,
    KN_SQUAD_ROLE_FLANKER = 2,
    KN_SQUAD_ROLE_OBJECTIVE = 3,
    KN_SQUAD_ROLE_LURKER = 4,
} kn_squad_role_t;

typedef enum kn_squad_behaviour {
    KN_BEH_NONE = 0,
    KN_BEH_TRADE_ON_CONTACT = 1,
    KN_BEH_ROTATE_ON_CALLOUT = 2,
    KN_BEH_HOLD_ANGLE = 3,
    KN_BEH_AVOID_OVEREXTEND = 4,
    KN_BEH_BREAK_PUSH = 5,
    KN_BEH_RETREAT_OUTNUMBERED = 6,
} kn_squad_behaviour_t;

typedef struct kn_squad_callout {
    int32_t enemy_sid;   /* -1 = unused */
    int32_t spotter_sid; /* first teammate with real LOS or damage event */
    double pos[3];
    double vel[3];
    double hp;
    double max_hp;
    double age_s;
    int spotter_count;
    int visible_now;
    int from_damage;
} kn_squad_callout_t;

typedef struct kn_squad_trade {
    int32_t victim_sid;
    int32_t killer_sid;
    double killer_pos[3];
    double age_s;
    int traded;
} kn_squad_trade_t;

typedef struct kn_squad_angle_lock {
    int32_t owner_sid;  /* -1 = unused */
    int32_t target_sid; /* -1 = angle-only lock */
    double anchor_pos[3];
    double yaw;
    double ttl_s;
} kn_squad_angle_lock_t;

typedef struct kn_squad_rotate_token {
    int active;
    int32_t holder_sid;
    double goal_pos[3];
    int priority; /* 0=none, 1=patrol, 2=callout, 3=objective, 4=trade */
    double age_s;
} kn_squad_rotate_token_t;

typedef struct kn_squad_blackboard {
    int32_t team;
    kn_squad_callout_t callouts[KN_SQUAD_MAX_CALLOUTS];
    int callout_count;
    kn_squad_trade_t trades[KN_SQUAD_MAX_KILLS];
    int trade_count;
    kn_squad_angle_lock_t locks[KN_SQUAD_MAX_LOCKS];
    int lock_count;
    int32_t focus_sid; /* -1 = none */
    kn_squad_rotate_token_t rotate;
    int obj_active;
    double obj_pos[3];
    int32_t obj_holder_sid;
    double centroid[3];
    int alive_count;
    int known_enemy_count;
    int push_detected;
} kn_squad_blackboard_t;

typedef struct kn_squad_decision {
    kn_squad_role_t role;
    kn_squad_behaviour_t behaviour;
    int32_t focus_sid;
    int32_t trade_target_sid;
    int has_rotate_goal;
    double rotate_goal[3];
    int hold_angle;
    double look_at[3];
    int should_suppress;
    int zero_wallhack_active;
} kn_squad_decision_t;

void kn_squad_board_reset(kn_squad_blackboard_t *bb, int32_t team);
void kn_squad_board_tick(kn_squad_blackboard_t *bb, double dt_s);
/* Zero-wallhack gate: returns -1 and refuses insert when !has_los && !from_damage. */
int kn_squad_board_post_callout(kn_squad_blackboard_t *bb, int32_t spotter_sid,
                                int32_t enemy_sid, const double pos[3],
                                const double vel[3], double hp, double max_hp,
                                int has_los, int from_damage);
void kn_squad_board_on_death(kn_squad_blackboard_t *bb, int32_t victim_sid,
                             int32_t killer_sid, const double killer_pos[3],
                             int same_team_victim);
int kn_squad_board_try_lock_angle(kn_squad_blackboard_t *bb, int32_t owner_sid,
                                  int32_t target_sid, const double anchor_pos[3],
                                  double yaw);
void kn_squad_board_release_locks_by(kn_squad_blackboard_t *bb, int32_t owner_sid);
int kn_squad_board_is_locked_by_other(const kn_squad_blackboard_t *bb,
                                      int32_t owner_sid, int32_t target_sid);
int kn_squad_board_set_objective(kn_squad_blackboard_t *bb, int active,
                                 const double obj_pos[3], int32_t holder_sid);
const kn_squad_callout_t *kn_squad_board_find_callout(const kn_squad_blackboard_t *bb,
                                                      int32_t enemy_sid);
int kn_squad_board_has_fresh_callout(const kn_squad_blackboard_t *bb,
                                     int32_t enemy_sid, double max_age_s);
const char *kn_squad_role_name(kn_squad_role_t role);
const char *kn_squad_behaviour_name(kn_squad_behaviour_t beh);

/* Attach a shared blackboard to multiple teammate contexts (NULL reverts to owned). */
void kn_policy_ctx_set_squad_board(kn_policy_ctx_t *ctx, kn_squad_blackboard_t *bb);
kn_squad_blackboard_t *kn_policy_ctx_squad_board(kn_policy_ctx_t *ctx);
void kn_policy_ctx_squad_on_death(kn_policy_ctx_t *ctx, int32_t victim_sid,
                                  int32_t killer_sid);
kn_squad_role_t kn_policy_ctx_last_role(const kn_policy_ctx_t *ctx);
kn_squad_behaviour_t kn_policy_ctx_last_behaviour(const kn_policy_ctx_t *ctx);
int32_t kn_policy_ctx_last_focus_sid(const kn_policy_ctx_t *ctx);
int kn_policy_ctx_last_squad_decision(const kn_policy_ctx_t *ctx,
                                      kn_squad_decision_t *out);

/* Default-context wrappers for kn_krunker.c */
void kn_policy_squad_on_death(int32_t victim_sid, int32_t killer_sid);
int kn_policy_last_role(void);
int kn_policy_last_behaviour(void);
int32_t kn_policy_last_focus_sid(void);
int kn_policy_last_squad_decision(kn_squad_decision_t *out);

#endif /* KN_POLICY_H */
