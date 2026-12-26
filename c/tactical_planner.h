#ifndef TACTICAL_PLANNER_H
#define TACTICAL_PLANNER_H

/*
 * Tier-2 Chess/Board-Game-Inspired Tactical & Strategic Planner (pure C11).
 *
 * Designed to run at 1-4 Hz alongside Tier-1 60 Hz motor/reflex policies
 * (crates/kr_bot_core, c/kn_policy.c). Operates over a discrete abstract
 * tactical map graph using zero-allocation adversarial MCTS (PUCT + minimax
 * opponent responses) and a multi-round history ring buffer for long-running
 * CS2 and Krunker matches.
 *
 * Compiles cleanly with:
 *   cc -std=c11 -O3 -Wall -Wextra -Werror
 */

#include <stdint.h>
#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Compile-time capacity limits (zero dynamic allocation in hot path). */
#define TP_MAX_ZONES        16
#define TP_MAX_NEIGHBORS    6
#define TP_MAX_TEAM         8
#define TP_HISTORY_CAP      32
#define TP_MAX_ACTIONS      16
#define TP_MAX_NODES        1024

/* Zone role flags (bitmask). */
#define TP_ZONE_NONE        0u
#define TP_ZONE_OBJ_A       (1u << 0)
#define TP_ZONE_OBJ_B       (1u << 1)
#define TP_ZONE_MID         (1u << 2)
#define TP_ZONE_FLANK       (1u << 3)
#define TP_ZONE_SPAWN_ALLY  (1u << 4)
#define TP_ZONE_SPAWN_ENEMY (1u << 5)
#define TP_ZONE_COVER       (1u << 6)
#define TP_ZONE_CHOKE       (1u << 7)

/* High-level tactical intents emitted to modulate Tier-1 60 Hz reflexes. */
typedef enum tp_intent {
    TP_INTENT_HOLD_ANGLE = 0,
    TP_INTENT_PEEK_TRADE = 1,
    TP_INTENT_FLANK = 2,
    TP_INTENT_ROTATE_OBJ = 3,
    TP_INTENT_SAVE_ECO = 4,
    TP_INTENT_BAIT_CROSSFIRE = 5,
    TP_INTENT_RETREAT_HEAL = 6,
    TP_INTENT_COUNT = 7
} tp_intent_t;

/* Supported game modes across CS2 and Krunker. */
typedef enum tp_game_mode {
    TP_MODE_BOMB = 0,
    TP_MODE_HARDPOINT = 1,
    TP_MODE_CTF = 2,
    TP_MODE_TDM_FFA = 3
} tp_game_mode_t;

/* Round buy classification for economy-aware planning. */
typedef enum tp_buy_type {
    TP_BUY_ECO = 0,
    TP_BUY_FORCE = 1,
    TP_BUY_FULL = 2
} tp_buy_type_t;

/* Round outcome classification for multi-round history tracking. */
typedef enum tp_round_outcome {
    TP_OUTCOME_ELIM = 0,
    TP_OUTCOME_BOMB_DETONATE = 1,
    TP_OUTCOME_BOMB_DEFUSE = 2,
    TP_OUTCOME_TIME = 3,
    TP_OUTCOME_OBJ_SCORE = 4,
    TP_OUTCOME_SAVE = 5
} tp_round_outcome_t;

/* Single zone/lane node in the abstract tactical map graph. */
typedef struct tp_zone {
    int32_t id;
    uint32_t flags;
    float center_x;
    float center_y;
    float center_z;
    float cover_rating;    /* [0.0, 1.0]: defensive advantage when holding */
    float exposure_rating; /* [0.0, 1.0]: crossfire risk when pushing */
    uint8_t neighbor_count;
    uint8_t neighbors[TP_MAX_NEIGHBORS];
    float travel_sec[TP_MAX_NEIGHBORS];
} tp_zone_t;

/* Abstract tactical graph with precomputed all-pairs travel distances. */
typedef struct tp_map_graph {
    int32_t num_zones;
    tp_zone_t zones[TP_MAX_ZONES];
    float dist_sec[TP_MAX_ZONES][TP_MAX_ZONES];
    uint8_t finalized;
} tp_map_graph_t;

/* Ally or self combatant state on the tactical graph. */
typedef struct tp_unit {
    int32_t zone;
    float hp;          /* 0..max_hp */
    float max_hp;      /* e.g. 100.0 */
    float armor;       /* 0..100 */
    float weapon_tier; /* 0.0 = eco/pistol, 0.5 = force/SMG, 1.0 = rifle/AWP */
    float ammo_frac;   /* [0.0, 1.0] */
    uint8_t has_utility;
    uint8_t in_contact; /* 1 if currently trading fire / spotted enemy */
    uint8_t alive;
} tp_unit_t;

/* Partial-observability belief for one enemy player. */
typedef struct tp_enemy_belief {
    int32_t last_seen_zone; /* -1 if never spotted this round */
    float time_since_seen_sec;
    float estimated_hp;
    float weapon_tier;
    uint8_t confirmed; /* 1 if currently spotted/active, 0 if inferred */
    uint8_t alive;
} tp_enemy_belief_t;

/* Active round/match objective state. */
typedef struct tp_objective {
    int32_t primary_zone;       /* Active bomb site, hardpoint hill, or target flag */
    int32_t secondary_zone;     /* Alternate site or home flag (-1 if unused) */
    uint8_t planted_or_active;  /* 1 if bomb planted / hill contested / flag taken */
    uint8_t we_hold_obj;        /* 1 if ally controls hill/flag/post-plant */
    float time_remaining_sec;   /* Round, bomb detonation, or hill timer */
    float action_time_sec;      /* Defuse time (5s/10s) or capture time */
} tp_objective_t;

/* Economy and match score context. */
typedef struct tp_economy {
    int32_t round_number;
    int32_t max_rounds;      /* e.g. 24 for CS2 MR12, 0 if endless */
    int32_t ally_score;
    int32_t enemy_score;
    int32_t ally_money;
    int32_t enemy_money_est;
    int32_t loss_streak;     /* 0..4 consecutive losses */
    tp_buy_type_t ally_buy;
    tp_buy_type_t enemy_buy_est;
    float save_gear_value;   /* [0.0, 1.0]: normalized value of self gear to save */
} tp_economy_t;

/* One completed round record stored in the multi-round ring buffer. */
typedef struct tp_round_record {
    uint32_t round_id;
    uint8_t won;
    tp_round_outcome_t outcome;
    tp_buy_type_t ally_buy;
    tp_buy_type_t enemy_buy;
    int32_t enemy_primary_zone; /* Zone where opponent committed (-1 if unknown) */
    int32_t enemy_flank_zone;   /* Zone where opponent lurked/flanked (-1 if none) */
    float enemy_aggression;     /* [0.0, 1.0]: 1.0 = fast rush, 0.0 = slow default */
    float round_duration_sec;
    int32_t ally_money_end;
    int32_t enemy_money_end_est;
} tp_round_record_t;

/* Fixed-size ring buffer tracking past rounds across long matches. */
typedef struct tp_match_history {
    tp_round_record_t records[TP_HISTORY_CAP];
    uint32_t head;  /* Next write index (0..TP_HISTORY_CAP-1) */
    uint32_t count; /* Valid entries (0..TP_HISTORY_CAP) */
    uint32_t total_rounds_seen;
} tp_match_history_t;

/* Derived opponent habit priors from multi-round match history. */
typedef struct tp_opponent_priors {
    float zone_attack_bias[TP_MAX_ZONES]; /* Probability opponent hits zone */
    float zone_flank_bias[TP_MAX_ZONES];  /* Probability opponent flanks zone */
    float rush_tendency;                  /* [0.0, 1.0] */
    float eco_exploit_factor;             /* [0.0, 1.0]: high if enemy likely eco */
    float ally_momentum;                  /* [-1.0, 1.0] */
    int32_t consecutive_losses;
    int32_t consecutive_wins;
    uint32_t rounds_sampled;
} tp_opponent_priors_t;

/* Complete input snapshot for one Tier-2 tactical planning cycle. */
typedef struct tp_state {
    tp_game_mode_t mode;
    uint8_t is_attacker; /* 1 = T-side/attacker, 0 = CT-side/defender */
    tp_unit_t self;
    int32_t ally_count;
    tp_unit_t allies[TP_MAX_TEAM];
    int32_t enemy_count;
    tp_enemy_belief_t enemies[TP_MAX_TEAM];
    tp_objective_t obj;
    tp_economy_t eco;
    float enemy_zone_prob[TP_MAX_ZONES]; /* Optional override; auto-filled if sum == 0 */
} tp_state_t;

/* Planner search configuration. */
typedef struct tp_config {
    uint32_t iterations;      /* MCTS simulations per plan (default: 128) */
    uint32_t max_depth;       /* Max adversarial plies (default: 4) */
    float c_puct;             /* Exploration constant (default: 1.35) */
    float discount;           /* Per-ply discount factor (default: 0.92) */
    float trade_window_sec;   /* Max travel time to count as tradeable (default: 2.5s) */
    uint64_t rng_seed;        /* Deterministic tie-break / rollout seed */
} tp_config_t;

/* Tier-2 tactical plan output sent to modulate Tier-1 60 Hz policy. */
typedef struct tp_plan {
    tp_intent_t intent;
    int32_t target_zone;
    int32_t anchor_zone;       /* Crossfire/trade partner zone, or -1 */
    float aggression;          /* [0.0, 1.0]: peek/push commitment bias */
    float shot_volume_bias;    /* [0.0, 1.0]: stealth/discipline (0) vs prefire (1) */
    float move_urgency;        /* [0.0, 1.0]: waypoint priority vs hold cover */
    float expected_value;      /* [-1.0, 1.0]: MCTS root Q-value */
    float confidence;          /* [0.0, 1.0]: root visit share of chosen action */
    uint32_t iterations_run;
    uint32_t nodes_used;
    float intent_scores[TP_INTENT_COUNT]; /* Best Q-value observed per intent */
} tp_plan_t;

/* Internal MCTS node (exposed in header so tp_planner_t can be stack/static allocated). */
typedef struct tp_mcts_node {
    int32_t parent;
    int32_t first_child;
    uint16_t num_children;
    uint8_t is_opponent_turn;
    uint8_t depth;
    uint8_t action_intent;
    int8_t action_zone;
    uint32_t visits;
    float value_sum;
    float prior;
} tp_mcts_node_t;

/* Reusable, zero-allocation planner workspace (one per bot or thread). */
typedef struct tp_planner {
    tp_config_t cfg;
    uint64_t rng_state;
    tp_mcts_node_t nodes[TP_MAX_NODES];
    uint32_t node_count;
} tp_planner_t;

/* -------------------------------------------------------------------------- */
/* Map Graph API                                                              */
/* -------------------------------------------------------------------------- */

void tp_graph_init(tp_map_graph_t *g);
int tp_graph_add_zone(tp_map_graph_t *g, uint32_t flags,
                      float x, float y, float z,
                      float cover_rating, float exposure_rating);
int tp_graph_connect(tp_map_graph_t *g, int32_t a, int32_t b, float travel_sec);
int tp_graph_finalize(tp_map_graph_t *g);
float tp_graph_dist(const tp_map_graph_t *g, int32_t a, int32_t b);

/* -------------------------------------------------------------------------- */
/* Multi-Round History Ring Buffer API                                        */
/* -------------------------------------------------------------------------- */

void tp_history_init(tp_match_history_t *hist);
void tp_history_push(tp_match_history_t *hist, const tp_round_record_t *rec);
const tp_round_record_t *tp_history_get_recent(const tp_match_history_t *hist,
                                               uint32_t age);
void tp_history_compute_priors(const tp_match_history_t *hist,
                               int32_t num_zones,
                               tp_opponent_priors_t *out_priors);

/* -------------------------------------------------------------------------- */
/* Planner API                                                                */
/* -------------------------------------------------------------------------- */

void tp_config_default(tp_config_t *cfg);
void tp_planner_init(tp_planner_t *planner, const tp_config_t *cfg);

/*
 * Run adversarial MCTS tactical search on the current abstract state.
 * hist may be NULL if no prior round history is available.
 * Returns 0 on success, -1 on invalid arguments.
 */
int tp_plan(tp_planner_t *planner,
            const tp_map_graph_t *graph,
            const tp_state_t *state,
            const tp_match_history_t *hist,
            tp_plan_t *out_plan);

/* Human-readable ASCII name for a tactical intent. */
const char *tp_intent_name(tp_intent_t intent);

#ifdef __cplusplus
}
#endif

#endif /* TACTICAL_PLANNER_H */
