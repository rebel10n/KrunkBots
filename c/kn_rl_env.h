#ifndef KN_RL_ENV_H
#define KN_RL_ENV_H

/*
 * Deterministic headless steppable Krunker RL environment in pure C11.
 *
 * Reuses the exact kn_policy_build_feature_vector() 48-dim observation
 * normalizer, the exact kn_map_los geometry/LOS engine, and the exact
 * kr_bot_core KRBOT1 (48->128->64->14) inference engine shared with the
 * live bot.
 */

#include <stddef.h>
#include <stdint.h>

#include "kn_map_los.h"
#include "kn_policy.h"

#ifdef __cplusplus
extern "C" {
#endif

#define KN_RL_OBS_DIM 48
#define KN_RL_ACT_DIM 14
#define KN_RL_MAX_ENEMIES 4
#define KN_RL_DEFAULT_MAX_STEPS 600u
#define KN_RL_NUM_MODES 38
#define KN_RL_NUM_WEAPONS 8
#define KN_RL_GRID_DIM 16
#define KN_RL_GRID_CELLS (KN_RL_GRID_DIM * KN_RL_GRID_DIM)

/* High-level objective category mapped from Krunker mode_id (0..37). */
typedef enum kn_rl_mode_cat {
    KN_RL_MODE_CAT_SLAYER = 0,
    KN_RL_MODE_CAT_TEAM_SLAYER = 1,
    KN_RL_MODE_CAT_HARDPOINT = 2,
    KN_RL_MODE_CAT_CTF = 3,
    KN_RL_MODE_CAT_DOMINATION = 4,
    KN_RL_MODE_CAT_DEPOSIT = 5,
    KN_RL_MODE_CAT_DEFUSE = 6,
    KN_RL_MODE_CAT_RACE = 7,
    KN_RL_MODE_CAT_INFECTED = 8,
    KN_RL_MODE_CAT_JUGGERNAUT = 9,
    KN_RL_MODE_CAT_SURVIVAL = 10,
    KN_RL_MODE_CAT_ZONE = 11
} kn_rl_mode_cat_t;

/* Named per-episode accumulated reward breakdown. */
typedef struct kn_rl_reward_terms {
    double alive_and_engaged;
    double movement_efficiency;
    double map_coverage;
    double corner_clearing;
    double time_to_contact;
    double objective_progress;
    double kills;
    double deaths;
    double damage_dealt;
    double damage_taken;
    double time_to_objective;
    double survival;
    double accuracy;
    double positioning_aux;
    double aim_convergence;
    double shot_accuracy;
    double hit_rate;
    double time_to_first_shot_s;
    double shot_volume;
    double first_shot_latency;
    double stuck_penalty;
    double bhop_speed;
    double combat_while_moving;
    double aim_focus_penalty;
    double total;
} kn_rl_reward_terms_t;

/* Per-episode diagnostic statistics (including 9 hard behavior + combat metrics). */
typedef struct kn_rl_episode_stats {
    uint32_t steps;
    uint32_t kills;
    uint32_t deaths;
    uint32_t shots_fired;
    uint32_t shots_hit;
    uint32_t headshots;
    uint32_t obj_completions;
    uint32_t alive_ticks;
    uint32_t moving_ticks;
    uint32_t stationary_alive_ticks;
    uint32_t stuck_events;
    uint32_t visited_cells;
    uint32_t navigable_cells;
    uint32_t enemy_reveal_events;
    int32_t ended_stuck;
    int32_t had_first_contact;
    double damage_dealt;
    double damage_taken;
    double objective_capture_s;
    double objective_progress_frac;
    double mean_speed;
    double top_speed;
    double time_to_first_objective_s;
    double time_to_first_contact_s;
    double moving_pct;
    double stationary_alive_pct;
    double map_coverage_pct;
    double enemy_reveal_rate;
    double kills_per_180s;
    double deaths_per_180s;
    int32_t reached_objective;
    int32_t map_index;
    int32_t map_boxes;
    int32_t mode_id;
    uint32_t visible_enemy_ticks;
    int32_t had_first_shot;
    double aim_convergence_rad;
    double shot_accuracy_pct;
    double hit_rate_pct;
    double time_to_first_shot_s;
    double max_bhop_chain;
    uint32_t aim_lock_ticks;
    double aim_lock_pct;
} kn_rl_episode_stats_t;

/* Internal actor state for self and scripted opponents. */
typedef struct kn_rl_actor {
    int32_t sid;
    double x;
    double y;
    double z;
    double vx;
    double vy;
    double vz;
    double yaw;
    double pitch;
    double hp;
    double max_hp;
    int32_t ammo;
    int32_t max_ammo;
    int32_t primary_weapon;
    int32_t secondary_weapon;
    int32_t primary_ammo;
    int32_t secondary_ammo;
    int32_t using_secondary;
    int32_t weapon;
    int32_t on_ground;
    int32_t crouching;
    int32_t ads_active;
    int32_t alive;
    double slide_timer;
    int32_t can_slide;
    double fire_cooldown_s;
    double reload_timer_s;
    double switch_cooldown_s;
    double melee_cooldown_s;
    double kranked_timer_s;
    double respawn_timer_s;
    double strafe_dir;
    double strafe_timer_s;
} kn_rl_actor_t;

/* 2D spatial acceleration grid for fast player-height solid collision checks. */
typedef struct kn_rl_col_grid {
    int32_t *indices;
    int32_t count;
    int32_t cell_offset[KN_RL_GRID_CELLS + 1];
    double min_x;
    double min_z;
    double inv_cell_x;
    double inv_cell_z;
    int32_t built;
} kn_rl_col_grid_t;

/* Headless steppable Krunker RL environment state. */
typedef struct kn_rl_env {
    char map_dir[512];
    kn_map_t map;
    kn_rl_col_grid_t col_grid;
    int map_loaded;
    int loaded_map_index;
    double map_center[3];
    double map_half_extents[3];
    double floor_y;

    uint64_t rng_state;
    uint64_t seed;
    double dt_s;
    uint32_t max_steps;
    uint32_t step_count;
    int done;

    int32_t mode_id;
    int32_t mode_category;
    int32_t team_score;
    int32_t enemy_team_score;

    kn_rl_actor_t self;
    kn_rl_actor_t enemies[KN_RL_MAX_ENEMIES];
    int enemy_count;

    double obj_pos[3];
    double obj_secondary_pos[3];
    double dom_zones[3][3];
    int32_t dom_owner[3];
    int32_t dom_active_idx;
    double obj_radius;
    double obj_capture_s;
    double obj_capture_target_s;
    double prev_obj_dist;
    int32_t obj_carrying_flag;
    int32_t obj_tokens_held;
    int32_t obj_contested;
    int32_t obj_bomb_planted;
    double obj_mode_timer_s;

    double air_time;
    double ground_time;
    int prev_on_ground;
    float bhop_chain;
    double strafe_phase;
    double stuck_s;
    double stuck_window_s;
    double stuck_anchor[3];
    double last_damaged_from[3];
    int has_damaged_from;
    double damage_memory_s;
    double prev_goal_yaw;
    double speed_accum;

    /* Behavior & exploration tracking (map coverage, contact, reveals, oscillation). */
    uint8_t visited_grid[KN_RL_GRID_CELLS];
    uint8_t navigable_grid[KN_RL_GRID_CELLS];
    uint32_t navigable_cell_count;
    int32_t prev_stuck_active;
    int32_t prev_enemy_los;
    double time_since_contact_s;
    double prev_self_pos[3];
    double prev_move_dir[2];
    double aim_err_rad_accum;
    double prev_aim_err_rad;

    kn_rl_reward_terms_t reward_terms;
    kn_rl_episode_stats_t stats;
    kn_bot_features_t last_features;
    float last_obs[KN_RL_OBS_DIM];

    /* Per-tick cached enemy LOS and horizontal squared distance. */
    uint8_t enemy_los_cache[KN_RL_MAX_ENEMIES];
    double enemy_dist_sq_cache[KN_RL_MAX_ENEMIES];
    int32_t enemy_cache_valid;
} kn_rl_env_t;

/* Return C struct sizes for FFI layout assertions. */
size_t kn_rl_env_sizeof(void);
size_t kn_rl_map_sizeof(void);

/* Initialize environment resources. map_dir may be NULL for the default official maps dir. */
int kn_rl_env_init(kn_rl_env_t *env, const char *map_dir);

/* Release map and environment resources. */
void kn_rl_env_destroy(kn_rl_env_t *env);

/* Set active Krunker game mode (0..37). Takes effect on next reset. */
int kn_rl_env_set_mode(kn_rl_env_t *env, int mode_id);

/* Return canonical short name for Krunker mode_id (0..37). */
const char *kn_rl_mode_name(int mode_id);

/* Return high-level mode category for Krunker mode_id (0..37). */
int kn_rl_mode_category(int mode_id);

/* Reset episode deterministically for (seed, map_index) using current mode_id. */
int kn_rl_env_reset(kn_rl_env_t *env, uint64_t seed, int map_index, float obs_out[KN_RL_OBS_DIM]);

/* Reset episode deterministically for (seed, map_index, mode_id). */
int kn_rl_env_reset_mode(kn_rl_env_t *env, uint64_t seed, int map_index, int mode_id,
                         float obs_out[KN_RL_OBS_DIM]);

/* Step environment by one tick (dt = 0.05s) using 14-dim KRBOT1 action vector. */
int kn_rl_env_step(kn_rl_env_t *env, const float action[KN_RL_ACT_DIM],
                   float obs_out[KN_RL_OBS_DIM], float *reward_out, int *done_out);

/* Copy the most recent 48-dim observation. */
int kn_rl_env_get_obs(const kn_rl_env_t *env, float obs_out[KN_RL_OBS_DIM]);

/* Copy accumulated named reward breakdown for the current episode. */
void kn_rl_env_get_reward_terms(const kn_rl_env_t *env, kn_rl_reward_terms_t *out);

/* Copy accumulated episode diagnostic stats. */
void kn_rl_env_get_stats(const kn_rl_env_t *env, kn_rl_episode_stats_t *out);

/* Serialize a reward breakdown struct as a compact JSON object.
 * Returns number of bytes written (excluding NUL), or -1 on error/truncation. */
int kn_rl_env_reward_terms_to_json(const kn_rl_reward_terms_t *terms, char *buf, size_t cap);

/* Shared KRBOT1 policy wrappers (backed by kr_bot_core / kn_policy, zero fork). */
int kn_rl_policy_load_file(const char *weights_path);
int kn_rl_policy_infer_action(const float obs[KN_RL_OBS_DIM], float action_out[KN_RL_ACT_DIM]);

/* Real NextbotOpponent baseline policy (nav-goal pursuit + bhop/sprint + LOS snap-aim
 * + instant fire + corner-peek/respawn loop) outputting 14-dim KRBOT1 action logits. */
int kn_rl_nextbot_action(const kn_rl_env_t *env, float action_out[KN_RL_ACT_DIM]);

/* Run a deterministic rollout verifying bit-exact observation & action parity
 * between kn_rl_env, kn_policy_build_feature_vector, and kr_bot_core_infer. */
int kn_rl_env_verify_policy_parity(kn_rl_env_t *env, const char *weights_path, uint64_t seed,
                                   int map_index, uint32_t steps, double *max_obs_err_out,
                                   double *max_act_err_out);

#ifdef __cplusplus
}
#endif

#endif /* KN_RL_ENV_H */
