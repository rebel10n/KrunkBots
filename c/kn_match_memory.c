#include "kn_match_memory.h"

#include <math.h>
#include <string.h>

/* Compile-time checks for power-of-two table capacities. */
_Static_assert((KN_MM_OPPONENT_CAP & (KN_MM_OPPONENT_CAP - 1u)) == 0u,
               "KN_MM_OPPONENT_CAP must be a power of two");
_Static_assert((KN_MM_OBSTACLE_CAP & (KN_MM_OBSTACLE_CAP - 1u)) == 0u,
               "KN_MM_OBSTACLE_CAP must be a power of two");

#define KN_MM_OPPONENT_MASK (KN_MM_OPPONENT_CAP - 1u)
#define KN_MM_OBSTACLE_MASK (KN_MM_OBSTACLE_CAP - 1u)

/* SplitMix64 finalizer: fast, uniform 64-bit hash. */
static inline uint64_t kn_mm_hash64(uint64_t x) {
    x ^= x >> 30;
    x *= 0xbf58476d1ce4e5b9ULL;
    x ^= x >> 27;
    x *= 0x94d049bb133111ebULL;
    x ^= x >> 31;
    return x;
}

static inline float kn_mm_clampf(float v, float lo, float hi) {
    if (v < lo) {
        return lo;
    }
    if (v > hi) {
        return hi;
    }
    return v;
}

/* Volatile 64-bit word zeroing so -O3 cannot elide match-end memory wipes. */
static void kn_mm_secure_zero(void *ptr, size_t len) {
    volatile unsigned char *p = (volatile unsigned char *)ptr;
    while (len > 0u && (((uintptr_t)p & 7u) != 0u)) {
        *p++ = 0u;
        len--;
    }
    volatile uint64_t *p64 = (volatile uint64_t *)p;
    size_t n64 = len / 8u;
    for (size_t i = 0; i < n64; ++i) {
        p64[i] = 0u;
    }
    p = (volatile unsigned char *)(p64 + n64);
    size_t rem = len & 7u;
    for (size_t i = 0; i < rem; ++i) {
        p[i] = 0u;
    }
}

static inline void kn_mm_update_last_seen(kn_mm_opponent_t *opp, uint64_t now_ms) {
    if (now_ms > opp->last_seen_ms) {
        opp->last_seen_ms = now_ms;
    }
}

static void kn_mm_recompute_danger(kn_mm_opponent_t *opp) {
    /* Bayesian-smoothed hit rate so a single lucky hit does not saturate. */
    float hit_factor = (float)(opp->hits_observed + 1u) /
                       (float)(opp->shots_observed + 4u);

    /* Reaction time factor: 80ms -> 1.0 (very dangerous), 800ms -> 0.0. */
    float reaction_factor = 0.5f;
    if (opp->reaction_samples > 0u) {
        float rt = kn_mm_clampf(opp->reaction_time_ms_ema, 80.0f, 800.0f);
        reaction_factor = 1.0f - (rt - 80.0f) / 720.0f;
    }

    /* Smoothed K/D dominance vs this bot. */
    float kd_factor = (float)(opp->kills_on_bot + 1u) /
                      (float)(opp->kills_on_bot + opp->deaths_to_bot + 2u);

    float peek_factor = kn_mm_clampf(opp->peek_aggression_ema, 0.0f, 1.0f);

    float score = 0.35f * hit_factor +
                  0.25f * reaction_factor +
                  0.25f * kd_factor +
                  0.15f * peek_factor;
    opp->danger_score = kn_mm_clampf(score, 0.0f, 1.0f);
}

static void kn_mm_recompute_avoidance(kn_mm_obstacle_t *obs) {
    float raw = 1.0f * (float)obs->stuck_events +
                0.6f * (float)obs->blocked_shots +
                2.0f * (float)obs->death_spots;
    obs->avoidance_score = raw / (raw + 3.0f);
}

static kn_mm_opponent_t *kn_mm_lookup_opponent_mut(kn_match_memory_t *mem,
                                                   uint64_t player_uid) {
    if (!mem || !mem->match_active || mem->occupied_opponents == 0u || player_uid == 0u) {
        return NULL;
    }
    uint32_t idx = (uint32_t)(kn_mm_hash64(player_uid) & KN_MM_OPPONENT_MASK);
    for (uint32_t i = 0; i < KN_MM_OPPONENT_CAP; ++i) {
        kn_mm_opponent_t *slot = &mem->opponents[(idx + i) & KN_MM_OPPONENT_MASK];
        if (!slot->occupied) {
            return NULL;
        }
        if (slot->player_uid == player_uid) {
            return slot;
        }
    }
    return NULL;
}

static uint32_t kn_mm_select_opponent_victim(const kn_match_memory_t *mem) {
    uint32_t best_departed = KN_MM_OPPONENT_CAP;
    uint64_t oldest_departed_ms = UINT64_MAX;
    uint32_t best_active = 0u;
    uint64_t oldest_active_ms = UINT64_MAX;

    for (uint32_t i = 0; i < KN_MM_OPPONENT_CAP; ++i) {
        const kn_mm_opponent_t *s = &mem->opponents[i];
        if (s->state == KN_MM_PLAYER_DEPARTED) {
            if (s->departed_ms <= oldest_departed_ms) {
                oldest_departed_ms = s->departed_ms;
                best_departed = i;
            }
        } else {
            if (s->last_seen_ms <= oldest_active_ms) {
                oldest_active_ms = s->last_seen_ms;
                best_active = i;
            }
        }
    }
    return (best_departed < KN_MM_OPPONENT_CAP) ? best_departed : best_active;
}

static kn_mm_opponent_t *kn_mm_get_or_create_opponent(kn_match_memory_t *mem,
                                                      uint64_t player_uid,
                                                      uint64_t now_ms,
                                                      int allow_restore) {
    if (!mem || !mem->match_active || player_uid == 0u) {
        return NULL;
    }

    uint32_t idx = (uint32_t)(kn_mm_hash64(player_uid) & KN_MM_OPPONENT_MASK);
    kn_mm_opponent_t *empty_slot = NULL;

    for (uint32_t i = 0; i < KN_MM_OPPONENT_CAP; ++i) {
        kn_mm_opponent_t *slot = &mem->opponents[(idx + i) & KN_MM_OPPONENT_MASK];
        if (!slot->occupied) {
            empty_slot = slot;
            break;
        }
        if (slot->player_uid == player_uid) {
            if (allow_restore && slot->state == KN_MM_PLAYER_DEPARTED) {
                slot->state = KN_MM_PLAYER_ACTIVE;
                slot->rejoin_count += 1u;
                kn_mm_update_last_seen(slot, now_ms);
                if (mem->departed_opponents > 0u) {
                    mem->departed_opponents -= 1u;
                }
                mem->active_opponents += 1u;
            }
            return slot;
        }
    }

    kn_mm_opponent_t *target = empty_slot;
    if (target) {
        mem->occupied_opponents += 1u;
    } else {
        /* Table is 100% full: evict in-place (occupied stays 1, probe chains intact). */
        uint32_t victim = kn_mm_select_opponent_victim(mem);
        target = &mem->opponents[victim];
        if (target->state == KN_MM_PLAYER_DEPARTED && mem->departed_opponents > 0u) {
            mem->departed_opponents -= 1u;
        } else if (target->state == KN_MM_PLAYER_ACTIVE && mem->active_opponents > 0u) {
            mem->active_opponents -= 1u;
        }
    }

    memset(target, 0, sizeof(*target));
    target->player_uid = player_uid;
    target->occupied = 1u;
    target->state = KN_MM_PLAYER_ACTIVE;
    target->first_seen_ms = now_ms;
    target->last_seen_ms = now_ms;
    kn_mm_recompute_danger(target);

    mem->active_opponents += 1u;
    return target;
}

static kn_mm_obstacle_t *kn_mm_get_or_create_obstacle(kn_match_memory_t *mem,
                                                      uint64_t spatial_key,
                                                      float x, float y, float z,
                                                      uint64_t now_ms) {
    if (!mem || !mem->match_active || spatial_key == 0u) {
        return NULL;
    }

    uint32_t idx = (uint32_t)(kn_mm_hash64(spatial_key) & KN_MM_OBSTACLE_MASK);
    kn_mm_obstacle_t *empty_slot = NULL;

    for (uint32_t i = 0; i < KN_MM_OBSTACLE_CAP; ++i) {
        kn_mm_obstacle_t *slot = &mem->obstacles[(idx + i) & KN_MM_OBSTACLE_MASK];
        if (!slot->occupied) {
            empty_slot = slot;
            break;
        }
        if (slot->spatial_key == spatial_key) {
            return slot;
        }
    }

    kn_mm_obstacle_t *target = empty_slot;
    if (target) {
        mem->occupied_obstacles += 1u;
    } else {
        /* Evict lowest avoidance_score (tie-break oldest timestamp). */
        uint32_t victim = 0u;
        float min_score = mem->obstacles[0].avoidance_score;
        uint64_t oldest_ms = mem->obstacles[0].last_event_ms;
        for (uint32_t i = 1; i < KN_MM_OBSTACLE_CAP; ++i) {
            const kn_mm_obstacle_t *s = &mem->obstacles[i];
            if (s->avoidance_score < min_score ||
                (s->avoidance_score == min_score && s->last_event_ms < oldest_ms)) {
                min_score = s->avoidance_score;
                oldest_ms = s->last_event_ms;
                victim = i;
            }
        }
        target = &mem->obstacles[victim];
    }

    memset(target, 0, sizeof(*target));
    target->spatial_key = spatial_key;
    target->occupied = 1u;
    target->center_x = x;
    target->center_y = y;
    target->center_z = z;
    target->last_event_ms = now_ms;
    return target;
}

/* ------------------------------------------------------------------ */
/* Lifecycle API                                                       */
/* ------------------------------------------------------------------ */

void kn_mm_init(kn_match_memory_t *mem, uint64_t bot_id) {
    if (!mem) {
        return;
    }
    kn_mm_secure_zero(mem, sizeof(*mem));
    mem->bot_id = bot_id;
}

void kn_mm_end_match(kn_match_memory_t *mem) {
    if (!mem) {
        return;
    }
    if (mem->match_active) {
        mem->matches_completed += 1u;
    }
    if (mem->occupied_opponents > 0u) {
        kn_mm_secure_zero(mem->opponents, sizeof(mem->opponents));
    }
    if (mem->occupied_obstacles > 0u) {
        kn_mm_secure_zero(mem->obstacles, sizeof(mem->obstacles));
    }
    mem->match_id = 0u;
    mem->match_start_ms = 0u;
    mem->match_active = 0u;
    mem->active_opponents = 0u;
    mem->departed_opponents = 0u;
    mem->occupied_opponents = 0u;
    mem->occupied_obstacles = 0u;
}

void kn_mm_begin_match(kn_match_memory_t *mem, uint64_t new_match_id, uint64_t now_ms) {
    if (!mem) {
        return;
    }
    kn_mm_end_match(mem);
    if (new_match_id == 0u) {
        return;
    }
    mem->match_id = new_match_id;
    mem->match_start_ms = now_ms;
    mem->match_active = 1u;
}

int kn_mm_is_match_active(const kn_match_memory_t *mem) {
    return (mem && mem->match_active) ? 1 : 0;
}

uint64_t kn_mm_match_id(const kn_match_memory_t *mem) {
    return (mem && mem->match_active) ? mem->match_id : 0u;
}

/* ------------------------------------------------------------------ */
/* Opponent Lifecycle & Learning API                                   */
/* ------------------------------------------------------------------ */

kn_mm_opponent_t *kn_mm_on_player_join(kn_match_memory_t *mem, uint64_t player_uid,
                                       uint64_t now_ms) {
    return kn_mm_get_or_create_opponent(mem, player_uid, now_ms, 1);
}

int kn_mm_on_player_leave(kn_match_memory_t *mem, uint64_t player_uid, uint64_t now_ms) {
    kn_mm_opponent_t *opp = kn_mm_lookup_opponent_mut(mem, player_uid);
    if (!opp) {
        return -1;
    }
    if (opp->state == KN_MM_PLAYER_ACTIVE) {
        opp->state = KN_MM_PLAYER_DEPARTED;
        opp->departed_ms = now_ms;
        if (mem->active_opponents > 0u) {
            mem->active_opponents -= 1u;
        }
        mem->departed_opponents += 1u;
    }
    return 0;
}

const kn_mm_opponent_t *kn_mm_find_opponent(const kn_match_memory_t *mem, uint64_t player_uid) {
    const kn_mm_opponent_t *opp = kn_mm_find_opponent_any(mem, player_uid);
    if (!opp || opp->state != KN_MM_PLAYER_ACTIVE) {
        return NULL;
    }
    return opp;
}

const kn_mm_opponent_t *kn_mm_find_opponent_any(const kn_match_memory_t *mem,
                                                uint64_t player_uid) {
    if (!mem || !mem->match_active || mem->occupied_opponents == 0u || player_uid == 0u) {
        return NULL;
    }
    uint32_t idx = (uint32_t)(kn_mm_hash64(player_uid) & KN_MM_OPPONENT_MASK);
    for (uint32_t i = 0; i < KN_MM_OPPONENT_CAP; ++i) {
        const kn_mm_opponent_t *slot = &mem->opponents[(idx + i) & KN_MM_OPPONENT_MASK];
        if (!slot->occupied) {
            return NULL;
        }
        if (slot->player_uid == player_uid) {
            return slot;
        }
    }
    return NULL;
}

int kn_mm_record_sighting(kn_match_memory_t *mem, uint64_t player_uid,
                          float x, float y, float z,
                          float vx, float vy, float vz,
                          uint8_t zone_id, uint8_t weapon_id, uint8_t class_id,
                          uint64_t now_ms) {
    kn_mm_opponent_t *opp = kn_mm_get_or_create_opponent(mem, player_uid, now_ms, 0);
    if (!opp || opp->state != KN_MM_PLAYER_ACTIVE) {
        return -1;
    }

    opp->sightings += 1u;
    opp->last_x = x;
    opp->last_y = y;
    opp->last_z = z;
    opp->last_vx = vx;
    opp->last_vy = vy;
    opp->last_vz = vz;
    kn_mm_update_last_seen(opp, now_ms);

    uint8_t z_idx = (uint8_t)(zone_id % KN_MM_NUM_ZONES);
    uint8_t w_idx = (uint8_t)(weapon_id % KN_MM_NUM_WEAPONS);
    uint8_t c_idx = (uint8_t)(class_id % KN_MM_NUM_CLASSES);

    opp->last_zone = z_idx;
    opp->last_weapon = w_idx;
    opp->last_class = c_idx;

    if (opp->zone_visits[z_idx] < UINT32_MAX) {
        opp->zone_visits[z_idx] += 1u;
    }
    if (opp->weapon_counts[w_idx] < UINT16_MAX) {
        opp->weapon_counts[w_idx] += 1u;
    }
    if (opp->weapon_counts[w_idx] >= opp->weapon_counts[opp->preferred_weapon]) {
        opp->preferred_weapon = w_idx;
    }
    if (opp->class_counts[c_idx] < UINT16_MAX) {
        opp->class_counts[c_idx] += 1u;
    }
    if (opp->class_counts[c_idx] >= opp->class_counts[opp->preferred_class]) {
        opp->preferred_class = c_idx;
    }

    return 0;
}

int kn_mm_record_peek(kn_match_memory_t *mem, uint64_t player_uid,
                      float aggression_sample, uint64_t now_ms) {
    kn_mm_opponent_t *opp = kn_mm_get_or_create_opponent(mem, player_uid, now_ms, 0);
    if (!opp || opp->state != KN_MM_PLAYER_ACTIVE) {
        return -1;
    }

    float clamped = kn_mm_clampf(aggression_sample, 0.0f, 1.0f);
    if (opp->peek_samples == 0u) {
        opp->peek_aggression_ema = clamped;
    } else {
        opp->peek_aggression_ema =
            (1.0f - KN_MM_EMA_ALPHA_PEEK) * opp->peek_aggression_ema +
            KN_MM_EMA_ALPHA_PEEK * clamped;
    }
    opp->peek_samples += 1u;
    kn_mm_update_last_seen(opp, now_ms);
    kn_mm_recompute_danger(opp);
    return 0;
}

int kn_mm_record_reaction(kn_match_memory_t *mem, uint64_t player_uid,
                          float reaction_ms, uint64_t now_ms) {
    kn_mm_opponent_t *opp = kn_mm_get_or_create_opponent(mem, player_uid, now_ms, 0);
    if (!opp || opp->state != KN_MM_PLAYER_ACTIVE) {
        return -1;
    }

    float clamped = kn_mm_clampf(reaction_ms, 1.0f, 5000.0f);
    if (opp->reaction_samples == 0u) {
        opp->reaction_time_ms_ema = clamped;
    } else {
        opp->reaction_time_ms_ema =
            (1.0f - KN_MM_EMA_ALPHA_REACTION) * opp->reaction_time_ms_ema +
            KN_MM_EMA_ALPHA_REACTION * clamped;
    }
    opp->reaction_samples += 1u;
    kn_mm_update_last_seen(opp, now_ms);
    kn_mm_recompute_danger(opp);
    return 0;
}

int kn_mm_record_shot(kn_match_memory_t *mem, uint64_t player_uid,
                      int hit, uint64_t now_ms) {
    kn_mm_opponent_t *opp = kn_mm_get_or_create_opponent(mem, player_uid, now_ms, 0);
    if (!opp || opp->state != KN_MM_PLAYER_ACTIVE) {
        return -1;
    }

    opp->shots_observed += 1u;
    if (hit) {
        opp->hits_observed += 1u;
    }
    opp->hit_rate = (float)opp->hits_observed / (float)opp->shots_observed;
    kn_mm_update_last_seen(opp, now_ms);
    kn_mm_recompute_danger(opp);
    return 0;
}

int kn_mm_record_combat_outcome(kn_match_memory_t *mem, uint64_t player_uid,
                                int opponent_killed_bot, uint64_t now_ms) {
    kn_mm_opponent_t *opp = kn_mm_get_or_create_opponent(mem, player_uid, now_ms, 0);
    if (!opp || opp->state != KN_MM_PLAYER_ACTIVE) {
        return -1;
    }

    if (opponent_killed_bot) {
        opp->kills_on_bot += 1u;
    } else {
        opp->deaths_to_bot += 1u;
    }
    kn_mm_update_last_seen(opp, now_ms);
    kn_mm_recompute_danger(opp);
    return 0;
}

size_t kn_mm_query_active_threats(const kn_match_memory_t *mem,
                                  const kn_mm_opponent_t **out_ptrs,
                                  size_t max_out) {
    if (!mem || !mem->match_active || mem->active_opponents == 0u || !out_ptrs || max_out == 0u) {
        return 0u;
    }

    size_t count = 0u;
    for (uint32_t i = 0; i < KN_MM_OPPONENT_CAP; ++i) {
        const kn_mm_opponent_t *s = &mem->opponents[i];
        if (!s->occupied || s->state != KN_MM_PLAYER_ACTIVE) {
            continue;
        }
        /* Insertion sort descending by danger_score into bounded output array. */
        size_t pos = count;
        if (count < max_out) {
            count += 1u;
        } else if (s->danger_score <= out_ptrs[max_out - 1u]->danger_score) {
            continue;
        } else {
            pos = max_out - 1u;
        }
        while (pos > 0u && s->danger_score > out_ptrs[pos - 1u]->danger_score) {
            out_ptrs[pos] = out_ptrs[pos - 1u];
            pos -= 1u;
        }
        out_ptrs[pos] = s;
    }
    return count;
}

const kn_mm_opponent_t *kn_mm_top_threat(const kn_match_memory_t *mem) {
    const kn_mm_opponent_t *top = NULL;
    if (kn_mm_query_active_threats(mem, &top, 1u) == 1u) {
        return top;
    }
    return NULL;
}

uint8_t kn_mm_opponent_top_zone(const kn_mm_opponent_t *opp) {
    if (!opp) {
        return 0u;
    }
    uint8_t best_zone = 0u;
    uint32_t best_visits = 0u;
    for (uint8_t z = 0; z < KN_MM_NUM_ZONES; ++z) {
        if (opp->zone_visits[z] > best_visits) {
            best_visits = opp->zone_visits[z];
            best_zone = z;
        }
    }
    return best_zone;
}

/* ------------------------------------------------------------------ */
/* Obstacle & Hazard Memory API                                        */
/* ------------------------------------------------------------------ */

uint64_t kn_mm_spatial_key(float x, float y, float z, uint32_t obstacle_tag) {
    int32_t cx = (int32_t)floorf(x / KN_MM_CELL_SIZE);
    int32_t cy = (int32_t)floorf(y / KN_MM_CELL_SIZE);
    int32_t cz = (int32_t)floorf(z / KN_MM_CELL_SIZE);

    /* Pack quantized 16-bit signed coords + 16-bit tag mix into 64 bits, then mix. */
    uint64_t k = ((uint64_t)(uint16_t)(cx & 0xFFFF) << 48) |
                 ((uint64_t)(uint16_t)(cy & 0xFFFF) << 32) |
                 ((uint64_t)(uint16_t)(cz & 0xFFFF) << 16) |
                 (uint64_t)(obstacle_tag & 0xFFFFu);
    k ^= kn_mm_hash64((uint64_t)obstacle_tag ^ ((uint64_t)(uint32_t)cx << 32));
    k = kn_mm_hash64(k);
    /* Reserve 0 as invalid key sentinel. */
    return (k == 0u) ? 1u : k;
}

int kn_mm_record_obstacle_event(kn_match_memory_t *mem, uint64_t spatial_key,
                                kn_mm_obstacle_event_t event_type,
                                float x, float y, float z, uint64_t now_ms) {
    kn_mm_obstacle_t *obs = kn_mm_get_or_create_obstacle(mem, spatial_key, x, y, z, now_ms);
    if (!obs) {
        return -1;
    }

    switch (event_type) {
    case KN_MM_OBS_STUCK:
        obs->stuck_events += 1u;
        break;
    case KN_MM_OBS_BLOCKED_SHOT:
        obs->blocked_shots += 1u;
        break;
    case KN_MM_OBS_DEATH_SPOT:
        obs->death_spots += 1u;
        break;
    default:
        return -1;
    }

    /* Running centroid refinement toward recent event location. */
    obs->center_x = 0.75f * obs->center_x + 0.25f * x;
    obs->center_y = 0.75f * obs->center_y + 0.25f * y;
    obs->center_z = 0.75f * obs->center_z + 0.25f * z;
    if (now_ms > obs->last_event_ms) {
        obs->last_event_ms = now_ms;
    }
    kn_mm_recompute_avoidance(obs);
    return 0;
}

const kn_mm_obstacle_t *kn_mm_find_obstacle(const kn_match_memory_t *mem,
                                            uint64_t spatial_key) {
    if (!mem || !mem->match_active || mem->occupied_obstacles == 0u || spatial_key == 0u) {
        return NULL;
    }
    uint32_t idx = (uint32_t)(kn_mm_hash64(spatial_key) & KN_MM_OBSTACLE_MASK);
    for (uint32_t i = 0; i < KN_MM_OBSTACLE_CAP; ++i) {
        const kn_mm_obstacle_t *slot = &mem->obstacles[(idx + i) & KN_MM_OBSTACLE_MASK];
        if (!slot->occupied) {
            return NULL;
        }
        if (slot->spatial_key == spatial_key) {
            return slot;
        }
    }
    return NULL;
}

float kn_mm_query_hazard_score(const kn_match_memory_t *mem,
                               float x, float y, float z, uint32_t obstacle_tag) {
    uint64_t key = kn_mm_spatial_key(x, y, z, obstacle_tag);
    const kn_mm_obstacle_t *obs = kn_mm_find_obstacle(mem, key);
    return obs ? obs->avoidance_score : 0.0f;
}

size_t kn_mm_query_top_hazards(const kn_match_memory_t *mem,
                               const kn_mm_obstacle_t **out_ptrs,
                               size_t max_out) {
    if (!mem || !mem->match_active || mem->occupied_obstacles == 0u || !out_ptrs || max_out == 0u) {
        return 0u;
    }

    size_t count = 0u;
    for (uint32_t i = 0; i < KN_MM_OBSTACLE_CAP; ++i) {
        const kn_mm_obstacle_t *s = &mem->obstacles[i];
        if (!s->occupied) {
            continue;
        }
        size_t pos = count;
        if (count < max_out) {
            count += 1u;
        } else if (s->avoidance_score <= out_ptrs[max_out - 1u]->avoidance_score) {
            continue;
        } else {
            pos = max_out - 1u;
        }
        while (pos > 0u && s->avoidance_score > out_ptrs[pos - 1u]->avoidance_score) {
            out_ptrs[pos] = out_ptrs[pos - 1u];
            pos -= 1u;
        }
        out_ptrs[pos] = s;
    }
    return count;
}
