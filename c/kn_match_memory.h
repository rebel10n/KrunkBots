#ifndef KN_MATCH_MEMORY_H
#define KN_MATCH_MEMORY_H

/*
 * Per-bot ephemeral match-scoped opponent and obstacle memory (pure C11).
 *
 * Design invariants:
 * - Strictly scoped to a single match_id. No cross-match carryover:
 *   kn_mm_end_match() and kn_mm_begin_match() securely wipe all opponent and
 *   obstacle slots.
 * - Fixed-capacity, zero dynamic allocation (zero heap churn).
 * - O(1) open-addressing hash lookup for both opponents and spatial obstacles.
 * - Exact ephemeral player lifecycle:
 *     - on_player_leave(): marks entry DEPARTED (excluded from active threat
 *       queries, profile retained in RAM for the duration of the match).
 *     - on_player_join(): restores full profile if DEPARTED in the same match
 *       (rejoin_count++), otherwise initializes a fresh profile.
 */

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Fixed power-of-two table capacities (zero heap allocation). */
#define KN_MM_OPPONENT_CAP 128u
#define KN_MM_OBSTACLE_CAP 512u

/* Histogram dimensions for opponent behavior modeling. */
#define KN_MM_NUM_ZONES    16u
#define KN_MM_NUM_WEAPONS  16u
#define KN_MM_NUM_CLASSES  16u

/* Spatial quantization cell size in world units. */
#define KN_MM_CELL_SIZE    16.0f

/* EMA smoothing factors. */
#define KN_MM_EMA_ALPHA_REACTION 0.25f
#define KN_MM_EMA_ALPHA_PEEK     0.25f

typedef enum kn_mm_player_state {
    KN_MM_PLAYER_EMPTY    = 0,
    KN_MM_PLAYER_ACTIVE   = 1,
    KN_MM_PLAYER_DEPARTED = 2
} kn_mm_player_state_t;

typedef enum kn_mm_obstacle_event {
    KN_MM_OBS_STUCK        = 0,
    KN_MM_OBS_BLOCKED_SHOT = 1,
    KN_MM_OBS_DEATH_SPOT   = 2
} kn_mm_obstacle_event_t;

typedef struct kn_mm_opponent {
    uint64_t player_uid;
    uint8_t  occupied;        /* 0 = empty hash slot, 1 = occupied */
    uint8_t  state;           /* kn_mm_player_state_t */
    uint8_t  last_weapon;
    uint8_t  last_class;
    uint8_t  preferred_weapon;
    uint8_t  preferred_class;
    uint8_t  last_zone;
    uint8_t  reserved0;

    uint32_t rejoin_count;
    uint32_t sightings;
    uint32_t peek_samples;
    uint32_t reaction_samples;
    uint32_t shots_observed;
    uint32_t hits_observed;
    uint32_t kills_on_bot;
    uint32_t deaths_to_bot;

    uint32_t zone_visits[KN_MM_NUM_ZONES];
    uint16_t weapon_counts[KN_MM_NUM_WEAPONS];
    uint16_t class_counts[KN_MM_NUM_CLASSES];

    float    peek_aggression_ema;   /* [0.0, 1.0] */
    float    reaction_time_ms_ema;  /* observed reaction latency in ms */
    float    hit_rate;              /* [0.0, 1.0] */
    float    danger_score;          /* [0.0, 1.0] composite threat score */

    float    last_x;
    float    last_y;
    float    last_z;
    float    last_vx;
    float    last_vy;
    float    last_vz;

    uint64_t first_seen_ms;
    uint64_t last_seen_ms;
    uint64_t departed_ms;
} kn_mm_opponent_t;

typedef struct kn_mm_obstacle {
    uint64_t spatial_key;
    uint8_t  occupied;        /* 0 = empty hash slot, 1 = occupied */
    uint8_t  reserved[3];

    uint32_t stuck_events;
    uint32_t blocked_shots;
    uint32_t death_spots;

    float    avoidance_score; /* [0.0, 1.0) composite hazard score */
    float    center_x;
    float    center_y;
    float    center_z;

    uint64_t last_event_ms;
} kn_mm_obstacle_t;

typedef struct kn_match_memory {
    uint64_t bot_id;
    uint64_t match_id;
    uint64_t match_start_ms;
    uint32_t match_active;
    uint32_t active_opponents;
    uint32_t departed_opponents;
    uint32_t occupied_opponents;
    uint32_t occupied_obstacles;
    uint32_t matches_completed;

    kn_mm_opponent_t opponents[KN_MM_OPPONENT_CAP];
    kn_mm_obstacle_t obstacles[KN_MM_OBSTACLE_CAP];
} kn_match_memory_t;

/* ------------------------------------------------------------------ */
/* Lifecycle API                                                       */
/* ------------------------------------------------------------------ */

/* Initialize a per-bot memory bank (no match active). */
void kn_mm_init(kn_match_memory_t *mem, uint64_t bot_id);

/* Securely wipe any prior match state and bind to new_match_id. */
void kn_mm_begin_match(kn_match_memory_t *mem, uint64_t new_match_id, uint64_t now_ms);

/* Securely wipe all opponent and obstacle memory and deactivate match. */
void kn_mm_end_match(kn_match_memory_t *mem);

int kn_mm_is_match_active(const kn_match_memory_t *mem);
uint64_t kn_mm_match_id(const kn_match_memory_t *mem);

/* ------------------------------------------------------------------ */
/* Opponent Lifecycle & Learning API                                   */
/* ------------------------------------------------------------------ */

/*
 * Player joins the current match.
 * If player_uid exists in the current match as DEPARTED, restores the full
 * learned profile immediately and increments rejoin_count.
 * If already ACTIVE, returns the existing profile.
 * Otherwise creates a fresh ACTIVE profile.
 * Returns NULL if mem is NULL, match is inactive, or player_uid == 0.
 */
kn_mm_opponent_t *kn_mm_on_player_join(kn_match_memory_t *mem, uint64_t player_uid,
                                       uint64_t now_ms);

/*
 * Player leaves the current match.
 * Marks the opponent DEPARTED (excluded from active threat queries) without
 * erasing learned statistics so a rejoin within the same match restores them.
 * Returns 0 on success, -1 if not found or invalid.
 */
int kn_mm_on_player_leave(kn_match_memory_t *mem, uint64_t player_uid, uint64_t now_ms);

/* O(1) lookup for an ACTIVE opponent (returns NULL if DEPARTED or absent). */
const kn_mm_opponent_t *kn_mm_find_opponent(const kn_match_memory_t *mem, uint64_t player_uid);

/* O(1) lookup for any opponent in the current match (ACTIVE or DEPARTED). */
const kn_mm_opponent_t *kn_mm_find_opponent_any(const kn_match_memory_t *mem,
                                                uint64_t player_uid);

/* Record a visual/telemetry sighting of an opponent. Auto-joins if unseen. */
int kn_mm_record_sighting(kn_match_memory_t *mem, uint64_t player_uid,
                          float x, float y, float z,
                          float vx, float vy, float vz,
                          uint8_t zone_id, uint8_t weapon_id, uint8_t class_id,
                          uint64_t now_ms);

/* Record an observed peek aggression sample in [0.0, 1.0]. */
int kn_mm_record_peek(kn_match_memory_t *mem, uint64_t player_uid,
                      float aggression_sample, uint64_t now_ms);

/* Record an observed reaction time sample in milliseconds. */
int kn_mm_record_reaction(kn_match_memory_t *mem, uint64_t player_uid,
                          float reaction_ms, uint64_t now_ms);

/* Record a shot fired by the opponent (hit = 0 or 1). */
int kn_mm_record_shot(kn_match_memory_t *mem, uint64_t player_uid,
                      int hit, uint64_t now_ms);

/* Record a kill/death event vs this bot (opponent_killed_bot = 1 if bot died). */
int kn_mm_record_combat_outcome(kn_match_memory_t *mem, uint64_t player_uid,
                                int opponent_killed_bot, uint64_t now_ms);

/*
 * Query ACTIVE opponents sorted descending by danger_score.
 * DEPARTED opponents are strictly excluded.
 * Returns number of pointers written (up to max_out).
 */
size_t kn_mm_query_active_threats(const kn_match_memory_t *mem,
                                  const kn_mm_opponent_t **out_ptrs,
                                  size_t max_out);

/* Return the highest-danger ACTIVE opponent, or NULL if none. */
const kn_mm_opponent_t *kn_mm_top_threat(const kn_match_memory_t *mem);

/* Return the most visited zone_id for an opponent (0 if none). */
uint8_t kn_mm_opponent_top_zone(const kn_mm_opponent_t *opp);

/* ------------------------------------------------------------------ */
/* Obstacle & Hazard Memory API                                        */
/* ------------------------------------------------------------------ */

/* Quantize (x, y, z) to a spatial cell and hash with obstacle_tag. */
uint64_t kn_mm_spatial_key(float x, float y, float z, uint32_t obstacle_tag);

/* Record a stuck event, blocked shot, or death spot at spatial_key. */
int kn_mm_record_obstacle_event(kn_match_memory_t *mem, uint64_t spatial_key,
                                kn_mm_obstacle_event_t event_type,
                                float x, float y, float z, uint64_t now_ms);

/* O(1) lookup for a recorded obstacle/hazard cell. */
const kn_mm_obstacle_t *kn_mm_find_obstacle(const kn_match_memory_t *mem,
                                            uint64_t spatial_key);

/* Convenience query returning avoidance_score at (x, y, z, obstacle_tag), or 0.0f. */
float kn_mm_query_hazard_score(const kn_match_memory_t *mem,
                               float x, float y, float z, uint32_t obstacle_tag);

/* Query obstacles sorted descending by avoidance_score. */
size_t kn_mm_query_top_hazards(const kn_match_memory_t *mem,
                               const kn_mm_obstacle_t **out_ptrs,
                               size_t max_out);

#ifdef __cplusplus
}
#endif

#endif /* KN_MATCH_MEMORY_H */
