#include "tactical_planner.h"

#include <math.h>
#include <string.h>

#define TP_INF_DIST 1.0e6f
#define TP_EPS      1.0e-6f

/* Opponent macro-actions used on odd MCTS plies. */
enum tp_opp_action {
    TP_OPP_HOLD_SITE = 0,
    TP_OPP_EXEC_OBJ = 1,
    TP_OPP_REFRAG_TRADE = 2,
    TP_OPP_FLANK_LURK = 3,
    TP_OPP_DISENGAGE_SAVE = 4,
    TP_OPP_ACTION_COUNT = 5
};

/* Compact internal simulation state copied per MCTS rollout step. */
typedef struct tp_sim_state {
    tp_game_mode_t mode;
    uint8_t is_attacker;

    int32_t self_zone;
    float self_hp;          /* Normalized [0, 1] */
    float self_weapon;      /* [0, 1] */
    uint8_t self_has_util;
    uint8_t self_alive;
    uint8_t self_saved;

    int32_t allies_alive;
    int32_t enemies_alive;
    float allies_power;     /* Effective combat power of living allies (excl. self) */
    float enemies_power;    /* Effective combat power of living enemies */

    int32_t nearest_ally_zone;
    float nearest_ally_dist;
    int32_t contact_ally_zone;
    float contact_ally_dist;
    int32_t trade_support_count;

    int32_t obj_zone;
    int32_t alt_obj_zone;
    uint8_t obj_active;
    uint8_t we_hold_obj;
    float time_rem;
    float action_time;

    tp_buy_type_t ally_buy;
    tp_buy_type_t enemy_buy;
    float save_gear_value;
    int32_t loss_streak;
    uint8_t is_match_point;

    float tactical_ev_delta;
    uint8_t last_ally_intent;
} tp_sim_state_t;

typedef struct tp_priors_cache {
    uint8_t valid;
    const tp_planner_t *planner;
    const tp_match_history_t *hist;
    uint32_t total_rounds_seen;
    uint32_t head;
    uint32_t count;
    uint32_t last_round_id;
    int32_t num_zones;
    tp_opponent_priors_t priors;
} tp_priors_cache_t;

static _Thread_local tp_priors_cache_t s_priors_cache;

typedef struct tp_candidate {
    uint8_t intent;
    int8_t zone;
    float prior;
} tp_candidate_t;

static float tp_clampf(float v, float lo, float hi) {
    if (v < lo) return lo;
    if (v > hi) return hi;
    return v;
}

static float tp_maxf(float a, float b) {
    return (a > b) ? a : b;
}

static float tp_minf(float a, float b) {
    return (a < b) ? a : b;
}

/* SplitMix64 / xorshift64* deterministic PRNG for tie-breaking. */
static uint64_t tp_rng_next(uint64_t *state) {
    uint64_t x = *state;
    if (x == 0u) {
        x = 0x9e3779b97f4a7c15ULL;
    }
    x ^= x >> 12;
    x ^= x << 25;
    x ^= x >> 27;
    *state = x;
    return x * 0x2545f4914f6cdd1dULL;
}

static float tp_rng_uniform(uint64_t *state) {
    return (float)((tp_rng_next(state) >> 40) & 0xFFFFFFu) / 16777216.0f;
}

/* -------------------------------------------------------------------------- */
/* Map Graph API                                                              */
/* -------------------------------------------------------------------------- */

void tp_graph_init(tp_map_graph_t *g) {
    if (!g) return;
    memset(g, 0, sizeof(*g));
    for (int i = 0; i < TP_MAX_ZONES; ++i) {
        for (int j = 0; j < TP_MAX_ZONES; ++j) {
            g->dist_sec[i][j] = (i == j) ? 0.0f : TP_INF_DIST;
        }
    }
}

int tp_graph_add_zone(tp_map_graph_t *g, uint32_t flags,
                      float x, float y, float z,
                      float cover_rating, float exposure_rating) {
    if (!g || g->num_zones >= TP_MAX_ZONES) return -1;
    int32_t id = g->num_zones++;
    tp_zone_t *zn = &g->zones[id];
    memset(zn, 0, sizeof(*zn));
    zn->id = id;
    zn->flags = flags;
    zn->center_x = x;
    zn->center_y = y;
    zn->center_z = z;
    zn->cover_rating = tp_clampf(cover_rating, 0.0f, 1.0f);
    zn->exposure_rating = tp_clampf(exposure_rating, 0.0f, 1.0f);
    g->finalized = 0;
    return id;
}

static int tp_zone_add_edge_oneway(tp_zone_t *zn, int32_t dst, float travel_sec) {
    for (uint8_t i = 0; i < zn->neighbor_count; ++i) {
        if ((int32_t)zn->neighbors[i] == dst) {
            if (travel_sec < zn->travel_sec[i]) {
                zn->travel_sec[i] = travel_sec;
            }
            return 0;
        }
    }
    if (zn->neighbor_count >= TP_MAX_NEIGHBORS) return -1;
    zn->neighbors[zn->neighbor_count] = (uint8_t)dst;
    zn->travel_sec[zn->neighbor_count] = travel_sec;
    zn->neighbor_count++;
    return 0;
}

int tp_graph_connect(tp_map_graph_t *g, int32_t a, int32_t b, float travel_sec) {
    if (!g || a < 0 || b < 0 || a >= g->num_zones || b >= g->num_zones) return -1;
    if (a == b || travel_sec <= 0.0f) return -1;
    if (tp_zone_add_edge_oneway(&g->zones[a], b, travel_sec) != 0) return -1;
    if (tp_zone_add_edge_oneway(&g->zones[b], a, travel_sec) != 0) return -1;
    if (travel_sec < g->dist_sec[a][b]) {
        g->dist_sec[a][b] = travel_sec;
        g->dist_sec[b][a] = travel_sec;
    }
    g->finalized = 0;
    return 0;
}

int tp_graph_finalize(tp_map_graph_t *g) {
    if (!g || g->num_zones <= 0 || g->num_zones > TP_MAX_ZONES) return -1;
    int32_t n = g->num_zones;
    for (int32_t i = 0; i < n; ++i) {
        for (int32_t j = 0; j < n; ++j) {
            g->dist_sec[i][j] = (i == j) ? 0.0f : TP_INF_DIST;
        }
        const tp_zone_t *zn = &g->zones[i];
        for (uint8_t k = 0; k < zn->neighbor_count; ++k) {
            int32_t nb = (int32_t)zn->neighbors[k];
            if (nb >= 0 && nb < n && zn->travel_sec[k] < g->dist_sec[i][nb]) {
                g->dist_sec[i][nb] = zn->travel_sec[k];
            }
        }
    }
    /* Floyd-Warshall all-pairs shortest travel time (n <= 16). */
    for (int32_t k = 0; k < n; ++k) {
        for (int32_t i = 0; i < n; ++i) {
            float dik = g->dist_sec[i][k];
            if (dik >= TP_INF_DIST * 0.5f) continue;
            for (int32_t j = 0; j < n; ++j) {
                float cand = dik + g->dist_sec[k][j];
                if (cand < g->dist_sec[i][j]) {
                    g->dist_sec[i][j] = cand;
                }
            }
        }
    }
    g->finalized = 1;
    return 0;
}

float tp_graph_dist(const tp_map_graph_t *g, int32_t a, int32_t b) {
    if (!g || a < 0 || b < 0 || a >= g->num_zones || b >= g->num_zones) {
        return TP_INF_DIST;
    }
    return g->dist_sec[a][b];
}

/* -------------------------------------------------------------------------- */
/* Multi-Round History Ring Buffer API                                        */
/* -------------------------------------------------------------------------- */

void tp_history_init(tp_match_history_t *hist) {
    if (!hist) return;
    memset(hist, 0, sizeof(*hist));
    if (s_priors_cache.valid && s_priors_cache.hist == hist) {
        s_priors_cache.valid = 0u;
    }
}

void tp_history_push(tp_match_history_t *hist, const tp_round_record_t *rec) {
    if (!hist || !rec) return;
    hist->records[hist->head] = *rec;
    hist->head = (hist->head + 1u) % TP_HISTORY_CAP;
    if (hist->count < TP_HISTORY_CAP) {
        hist->count++;
    }
    hist->total_rounds_seen++;
    if (s_priors_cache.valid && s_priors_cache.hist == hist) {
        s_priors_cache.valid = 0u;
    }
}

const tp_round_record_t *tp_history_get_recent(const tp_match_history_t *hist,
                                               uint32_t age) {
    if (!hist || age >= hist->count) return NULL;
    uint32_t idx = (hist->head + TP_HISTORY_CAP - 1u - age) % TP_HISTORY_CAP;
    return &hist->records[idx];
}

void tp_history_compute_priors(const tp_match_history_t *hist,
                               int32_t num_zones,
                               tp_opponent_priors_t *out_priors) {
    if (!out_priors) return;
    memset(out_priors, 0, sizeof(*out_priors));

    if (num_zones <= 0) num_zones = 1;
    if (num_zones > TP_MAX_ZONES) num_zones = TP_MAX_ZONES;

    float unif = 1.0f / (float)num_zones;
    if (!hist || hist->count == 0u) {
        for (int32_t z = 0; z < num_zones; ++z) {
            out_priors->zone_attack_bias[z] = unif;
            out_priors->zone_flank_bias[z] = unif * 0.25f;
        }
        out_priors->rush_tendency = 0.5f;
        out_priors->eco_exploit_factor = 0.0f;
        out_priors->ally_momentum = 0.0f;
        return;
    }

    float attack_acc[TP_MAX_ZONES];
    float flank_acc[TP_MAX_ZONES];
    memset(attack_acc, 0, sizeof(attack_acc));
    memset(flank_acc, 0, sizeof(flank_acc));

    float total_w = 0.0f;
    float attack_w = 0.0f;
    float rush_w = 0.0f;
    float mom_w = 0.0f;
    float w = 1.0f;
    const float decay = 0.85f;

    int32_t streak_wins = 0;
    int32_t streak_losses = 0;
    uint8_t streak_open = 1;
    uint8_t first_won = 0;

    for (uint32_t age = 0; age < hist->count; ++age) {
        const tp_round_record_t *r = tp_history_get_recent(hist, age);
        if (!r) break;

        if (age == 0u) {
            first_won = r->won ? 1u : 0u;
        }
        if (streak_open) {
            if ((r->won ? 1u : 0u) == first_won) {
                if (first_won) streak_wins++;
                else streak_losses++;
            } else {
                streak_open = 0;
            }
        }

        if (r->enemy_primary_zone >= 0 && r->enemy_primary_zone < num_zones) {
            attack_acc[r->enemy_primary_zone] += w;
            attack_w += w;
        }
        if (r->enemy_flank_zone >= 0 && r->enemy_flank_zone < num_zones) {
            flank_acc[r->enemy_flank_zone] += w;
        }

        float fast_score = tp_clampf(r->enemy_aggression, 0.0f, 1.0f);
        if (r->round_duration_sec > 0.0f && r->round_duration_sec < 35.0f) {
            fast_score = tp_clampf(fast_score + 0.15f, 0.0f, 1.0f);
        }
        rush_w += w * fast_score;
        mom_w += w * (r->won ? 1.0f : -1.0f);

        total_w += w;
        w *= decay;
    }

    /* Laplace smoothing keeps unseen zones non-zero while respecting strong habits. */
    float smooth = 0.35f;
    float denom = attack_w + smooth * (float)num_zones;
    for (int32_t z = 0; z < num_zones; ++z) {
        out_priors->zone_attack_bias[z] = (attack_acc[z] + smooth) / denom;
        out_priors->zone_flank_bias[z] =
            tp_clampf(flank_acc[z] / tp_maxf(total_w, TP_EPS), 0.0f, 1.0f);
    }

    out_priors->rush_tendency = tp_clampf(rush_w / tp_maxf(total_w, TP_EPS), 0.0f, 1.0f);
    out_priors->ally_momentum = tp_clampf(mom_w / tp_maxf(total_w, TP_EPS), -1.0f, 1.0f);
    out_priors->consecutive_wins = streak_wins;
    out_priors->consecutive_losses = streak_losses;
    out_priors->rounds_sampled = hist->count;

    /* Estimate whether opponent is likely forced into an eco/save round. */
    const tp_round_record_t *last = tp_history_get_recent(hist, 0u);
    if (last && last->won && last->enemy_money_end_est > 0 && last->enemy_money_end_est < 2600) {
        float scarcity = (2600.0f - (float)last->enemy_money_end_est) / 2600.0f;
        out_priors->eco_exploit_factor = tp_clampf(0.45f + 0.55f * scarcity, 0.0f, 1.0f);
    } else if (last && last->enemy_buy == TP_BUY_ECO && !last->won) {
        out_priors->eco_exploit_factor = 0.25f;
    } else {
        out_priors->eco_exploit_factor = 0.0f;
    }
}

/* -------------------------------------------------------------------------- */
/* Internal Tactical Model & MCTS Implementation                              */
/* -------------------------------------------------------------------------- */

static void tp_build_sim_state(const tp_map_graph_t *g,
                               const tp_state_t *st,
                               const tp_opponent_priors_t *priors,
                               float trade_window_sec,
                               tp_sim_state_t *sim,
                               float *enemy_prob) {
    memset(sim, 0, sizeof(*sim));
    memset(enemy_prob, 0, sizeof(float) * TP_MAX_ZONES);
    int32_t n = g->num_zones;

    sim->mode = st->mode;
    sim->is_attacker = st->is_attacker ? 1u : 0u;
    sim->self_zone = (st->self.zone >= 0 && st->self.zone < n) ? st->self.zone : 0;
    float max_hp = (st->self.max_hp > 1.0f) ? st->self.max_hp : 100.0f;
    sim->self_hp = tp_clampf(st->self.hp / max_hp, 0.0f, 1.0f);
    sim->self_weapon = tp_clampf(st->self.weapon_tier, 0.0f, 1.0f);
    sim->self_has_util = st->self.has_utility;
    sim->self_alive = st->self.alive ? 1u : 0u;

    sim->allies_alive = sim->self_alive ? 1 : 0;
    sim->nearest_ally_zone = -1;
    sim->nearest_ally_dist = TP_INF_DIST;
    sim->contact_ally_zone = -1;
    sim->contact_ally_dist = TP_INF_DIST;

    int32_t ac = st->ally_count;
    if (ac > TP_MAX_TEAM) ac = TP_MAX_TEAM;
    for (int32_t i = 0; i < ac; ++i) {
        const tp_unit_t *a = &st->allies[i];
        if (!a->alive) continue;
        sim->allies_alive++;
        float amax = (a->max_hp > 1.0f) ? a->max_hp : 100.0f;
        float ahp = tp_clampf(a->hp / amax, 0.05f, 1.0f);
        float aw = tp_clampf(a->weapon_tier, 0.1f, 1.0f);
        sim->allies_power += (0.55f + 0.45f * ahp) * (0.45f + 0.55f * aw);

        if (a->zone >= 0 && a->zone < n) {
            float d = tp_graph_dist(g, sim->self_zone, a->zone);
            if (d < sim->nearest_ally_dist) {
                sim->nearest_ally_dist = d;
                sim->nearest_ally_zone = a->zone;
            }
            if (d <= trade_window_sec) {
                sim->trade_support_count++;
            }
            if (a->in_contact && d < sim->contact_ally_dist) {
                sim->contact_ally_dist = d;
                sim->contact_ally_zone = a->zone;
            }
        }
    }

    int32_t ec = st->enemy_count;
    if (ec > TP_MAX_TEAM) ec = TP_MAX_TEAM;

    float explicit_prob_sum = 0.0f;
    for (int32_t z = 0; z < n; ++z) {
        if (st->enemy_zone_prob[z] > 0.0f) {
            explicit_prob_sum += st->enemy_zone_prob[z];
        }
    }

    for (int32_t i = 0; i < ec; ++i) {
        const tp_enemy_belief_t *e = &st->enemies[i];
        if (!e->alive) continue;
        sim->enemies_alive++;
        float ehp = tp_clampf(e->estimated_hp / 100.0f, 0.10f, 1.0f);
        float ew = tp_clampf(e->weapon_tier, 0.1f, 1.0f);
        sim->enemies_power += (0.55f + 0.45f * ehp) * (0.45f + 0.55f * ew);

        if (explicit_prob_sum <= TP_EPS) {
            if (e->last_seen_zone >= 0 && e->last_seen_zone < n) {
                float freshness = expf(-0.08f * tp_maxf(e->time_since_seen_sec, 0.0f));
                float weight = e->confirmed ? 1.0f : (0.35f + 0.55f * freshness);
                enemy_prob[e->last_seen_zone] += weight;
                /* Spread stale uncertainty to neighbors. */
                float spread = (1.0f - freshness) * 0.35f;
                const tp_zone_t *zn = &g->zones[e->last_seen_zone];
                if (zn->neighbor_count > 0 && spread > 0.01f) {
                    float per_nb = spread / (float)zn->neighbor_count;
                    for (uint8_t k = 0; k < zn->neighbor_count; ++k) {
                        enemy_prob[zn->neighbors[k]] += per_nb;
                    }
                }
            } else {
                /* Unspotted enemy: distribute according to multi-round habit priors. */
                for (int32_t z = 0; z < n; ++z) {
                    enemy_prob[z] += priors->zone_attack_bias[z] * 0.85f +
                                     priors->zone_flank_bias[z] * 0.15f;
                }
            }
        }
    }

    if (explicit_prob_sum > TP_EPS) {
        for (int32_t z = 0; z < n; ++z) {
            enemy_prob[z] = tp_maxf(st->enemy_zone_prob[z], 0.0f) / explicit_prob_sum;
        }
    } else {
        /* Blend in multi-round priors so unconfirmed lanes reflect opponent tendencies. */
        float sum = 0.0f;
        float prior_weight = (priors->rounds_sampled > 0u) ? 0.55f : 0.15f;
        for (int32_t z = 0; z < n; ++z) {
            enemy_prob[z] += prior_weight * priors->zone_attack_bias[z];
            sum += enemy_prob[z];
        }
        if (sum > TP_EPS) {
            for (int32_t z = 0; z < n; ++z) {
                enemy_prob[z] /= sum;
            }
        } else {
            for (int32_t z = 0; z < n; ++z) {
                enemy_prob[z] = 1.0f / (float)n;
            }
        }
    }

    sim->obj_zone = (st->obj.primary_zone >= 0 && st->obj.primary_zone < n)
                        ? st->obj.primary_zone : -1;
    sim->alt_obj_zone = (st->obj.secondary_zone >= 0 && st->obj.secondary_zone < n)
                            ? st->obj.secondary_zone : -1;
    sim->obj_active = st->obj.planted_or_active ? 1u : 0u;
    sim->we_hold_obj = st->obj.we_hold_obj ? 1u : 0u;
    sim->time_rem = tp_maxf(st->obj.time_remaining_sec, 0.0f);
    sim->action_time = tp_maxf(st->obj.action_time_sec, 0.0f);

    sim->ally_buy = st->eco.ally_buy;
    sim->enemy_buy = st->eco.enemy_buy_est;
    sim->save_gear_value = tp_clampf(st->eco.save_gear_value, 0.0f, 1.0f);
    sim->loss_streak = st->eco.loss_streak;

    if (st->eco.max_rounds > 0) {
        int32_t half = st->eco.max_rounds / 2;
        if (st->eco.ally_score >= half || st->eco.enemy_score >= half) {
            sim->is_match_point = 1u;
        }
    }
}

static int32_t tp_find_safest_zone(const tp_map_graph_t *g,
                                   const tp_sim_state_t *sim,
                                   const float *enemy_prob) {
    int32_t best = sim->self_zone;
    float best_score = -1.0e9f;
    for (int32_t z = 0; z < g->num_zones; ++z) {
        float score = g->zones[z].cover_rating * 0.6f -
                      enemy_prob[z] * 2.5f -
                      g->zones[z].exposure_rating * 0.4f;
        if (g->zones[z].flags & TP_ZONE_SPAWN_ALLY) {
            score += 0.55f;
        }
        float d = tp_graph_dist(g, sim->self_zone, z);
        score -= 0.04f * tp_minf(d, 20.0f);
        if (score > best_score) {
            best_score = score;
            best = z;
        }
    }
    return best;
}

static int32_t tp_find_best_flank_zone(const tp_map_graph_t *g,
                                       const tp_sim_state_t *sim,
                                       const float *enemy_prob) {
    int32_t best = -1;
    float best_score = -1.0e9f;
    for (int32_t z = 0; z < g->num_zones; ++z) {
        if (z == sim->self_zone) continue;
        float d_self = tp_graph_dist(g, sim->self_zone, z);
        if (d_self > 12.0f) continue;

        float score = 0.0f;
        if (g->zones[z].flags & TP_ZONE_FLANK) score += 0.9f;
        if (g->zones[z].flags & TP_ZONE_MID) score += 0.35f;
        score += (1.0f - enemy_prob[z]) * 0.65f;
        score -= g->zones[z].exposure_rating * 0.35f;
        score -= 0.06f * d_self;

        if (sim->obj_zone >= 0) {
            float d_obj = tp_graph_dist(g, z, sim->obj_zone);
            if (d_obj <= 6.5f) score += 0.45f;
        }
        if (score > best_score) {
            best_score = score;
            best = z;
        }
    }
    return best;
}

static int32_t tp_find_retreat_zone(const tp_map_graph_t *g,
                                    const tp_sim_state_t *sim,
                                    const float *enemy_prob) {
    const tp_zone_t *cur = &g->zones[sim->self_zone];
    int32_t best = sim->self_zone;
    float best_score = cur->cover_rating - enemy_prob[sim->self_zone] * 2.0f;
    for (uint8_t i = 0; i < cur->neighbor_count; ++i) {
        int32_t nb = (int32_t)cur->neighbors[i];
        float s = g->zones[nb].cover_rating * 1.15f -
                  enemy_prob[nb] * 2.2f -
                  g->zones[nb].exposure_rating * 0.5f -
                  0.05f * cur->travel_sec[i];
        if (s > best_score) {
            best_score = s;
            best = nb;
        }
    }
    return best;
}

static int32_t tp_find_highest_threat_zone(const tp_map_graph_t *g,
                                           const tp_sim_state_t *sim,
                                           const float *enemy_prob) {
    int32_t best = sim->self_zone;
    float best_p = -1.0f;
    for (int32_t z = 0; z < g->num_zones; ++z) {
        if (enemy_prob[z] > best_p) {
            best_p = enemy_prob[z];
            best = z;
        }
    }
    return best;
}

static void tp_add_candidate(tp_candidate_t *cands, int *count,
                             uint8_t intent, int32_t zone, float prior) {
    if (*count >= TP_MAX_ACTIONS || zone < 0) return;
    for (int i = 0; i < *count; ++i) {
        if (cands[i].intent == intent && (int32_t)cands[i].zone == zone) {
            if (prior > cands[i].prior) cands[i].prior = prior;
            return;
        }
    }
    cands[*count].intent = intent;
    cands[*count].zone = (int8_t)zone;
    cands[*count].prior = tp_maxf(prior, 0.02f);
    (*count)++;
}

/* Generate pruned, prior-weighted ally tactical macro-actions. */
static int tp_generate_ally_actions(const tp_map_graph_t *g,
                                    const tp_sim_state_t *sim,
                                    const float *enemy_prob,
                                    const tp_opponent_priors_t *priors,
                                    float trade_window_sec,
                                    tp_candidate_t *out_cands) {
    int count = 0;
    float self_enemy_p = enemy_prob[sim->self_zone];
    float dist_to_obj = (sim->obj_zone >= 0)
                            ? tp_graph_dist(g, sim->self_zone, sim->obj_zone)
                            : TP_INF_DIST;
    int outnumbered = (sim->enemies_alive > sim->allies_alive) ? 1 : 0;
    int heavy_outnumbered = (sim->enemies_alive >= sim->allies_alive + 2) ? 1 : 0;

    /* 1. HOLD_ANGLE at current zone (or predicted hot zone if defending early). */
    float hold_prior = 0.22f + 0.20f * g->zones[sim->self_zone].cover_rating;
    if (sim->we_hold_obj && sim->self_zone == sim->obj_zone) {
        hold_prior += 0.35f;
    }
    if (!sim->is_attacker && !sim->obj_active && self_enemy_p > 0.22f) {
        hold_prior += 0.22f;
    }
    if (sim->allies_alive == 1 && sim->enemies_alive == 2 && sim->self_hp > 0.45f) {
        /* 1v2 clutch: isolating angles is a strong baseline. */
        hold_prior += 0.25f;
    }
    tp_add_candidate(out_cands, &count, TP_INTENT_HOLD_ANGLE, sim->self_zone, hold_prior);

    /* 2. PEEK_TRADE when an ally is actively in contact or we can refrag. */
    if (sim->contact_ally_zone >= 0 && sim->contact_ally_dist <= trade_window_sec * 1.8f) {
        float trade_prior = (sim->contact_ally_dist <= trade_window_sec) ? 0.95f : 0.45f;
        if (sim->self_hp < 0.25f) trade_prior *= 0.55f;
        tp_add_candidate(out_cands, &count, TP_INTENT_PEEK_TRADE,
                         sim->contact_ally_zone, trade_prior);
    } else {
        int32_t hot = tp_find_highest_threat_zone(g, sim, enemy_prob);
        if (tp_graph_dist(g, sim->self_zone, hot) <= trade_window_sec * 1.5f) {
            float p = 0.18f + (outnumbered ? 0.0f : 0.20f) + priors->eco_exploit_factor * 0.15f;
            tp_add_candidate(out_cands, &count, TP_INTENT_PEEK_TRADE, hot, p);
        }
    }

    /* 3. BAIT_CROSSFIRE when a living ally is nearby to form a 2-angle trap. */
    if (sim->nearest_ally_zone >= 0 && sim->nearest_ally_dist <= trade_window_sec * 1.5f) {
        float cf_prior = 0.30f + 0.25f * g->zones[sim->self_zone].cover_rating;
        if (sim->contact_ally_zone < 0 && sim->trade_support_count > 0) {
            cf_prior += 0.28f;
        }
        if (sim->we_hold_obj || (!sim->is_attacker && !sim->obj_active)) {
            cf_prior += 0.18f;
        }
        tp_add_candidate(out_cands, &count, TP_INTENT_BAIT_CROSSFIRE,
                         sim->self_zone, cf_prior);
    }

    /* 4. ROTATE_OBJ toward active objective or predicted opponent hit site. */
    if (sim->obj_zone >= 0 && sim->self_zone != sim->obj_zone) {
        float rot_prior = 0.22f;
        if (sim->obj_active && !sim->we_hold_obj) {
            float margin = sim->time_rem - (dist_to_obj + sim->action_time);
            if (margin >= -1.0f && margin <= 16.0f) {
                rot_prior += 0.80f;
            } else if (margin > 16.0f) {
                rot_prior += 0.45f;
            } else {
                rot_prior = 0.08f; /* Mathematically too late to reach/defuse. */
            }
        } else if (sim->mode == TP_MODE_HARDPOINT || sim->mode == TP_MODE_CTF) {
            rot_prior += 0.40f;
        } else if (!sim->is_attacker && priors->zone_attack_bias[sim->obj_zone] > 0.38f) {
            rot_prior += 0.32f;
        }
        tp_add_candidate(out_cands, &count, TP_INTENT_ROTATE_OBJ, sim->obj_zone, rot_prior);
    }
    if (sim->alt_obj_zone >= 0 && sim->alt_obj_zone != sim->self_zone &&
        sim->alt_obj_zone != sim->obj_zone) {
        float alt_p = 0.15f;
        if (!sim->is_attacker && !sim->obj_active &&
            priors->zone_attack_bias[sim->alt_obj_zone] > 0.42f) {
            alt_p += 0.48f;
        }
        tp_add_candidate(out_cands, &count, TP_INTENT_ROTATE_OBJ, sim->alt_obj_zone, alt_p);
    }

    /* 5. FLANK along a flank/mid route when time permits. */
    int32_t flank_z = tp_find_best_flank_zone(g, sim, enemy_prob);
    if (flank_z >= 0) {
        float flank_prior = 0.18f;
        float d_flank = tp_graph_dist(g, sim->self_zone, flank_z);
        if (sim->time_rem > d_flank + sim->action_time + 8.0f) {
            flank_prior += 0.18f;
            if (sim->allies_alive >= 2 && sim->contact_ally_zone >= 0 &&
                sim->contact_ally_dist > trade_window_sec) {
                flank_prior += 0.25f; /* Too far to instant-trade, flank instead. */
            }
        } else {
            flank_prior *= 0.35f;
        }
        tp_add_candidate(out_cands, &count, TP_INTENT_FLANK, flank_z, flank_prior);
    }

    /* 6. SAVE_ECO when preserving expensive gear in low-probability bomb rounds. */
    if (sim->mode == TP_MODE_BOMB) {
        int32_t safe_z = tp_find_safest_zone(g, sim, enemy_prob);
        float save_prior = 0.06f;
        if (!sim->is_match_point) {
            float margin = sim->time_rem - (dist_to_obj + sim->action_time);
            if (heavy_outnumbered && sim->save_gear_value >= 0.55f) {
                save_prior += 0.78f;
            }
            if (sim->obj_active && !sim->we_hold_obj && margin < 0.0f &&
                sim->save_gear_value >= 0.40f) {
                save_prior += 0.85f; /* Impossible retake timer: save weapon. */
            }
            if (sim->ally_buy == TP_BUY_ECO && outnumbered && sim->save_gear_value >= 0.65f) {
                save_prior += 0.40f; /* Saved hero rifle on eco round. */
            }
        }
        tp_add_candidate(out_cands, &count, TP_INTENT_SAVE_ECO, safe_z, save_prior);
    }

    /* 7. RETREAT_HEAL when low HP or exposed without urgent objective lock. */
    int32_t retreat_z = tp_find_retreat_zone(g, sim, enemy_prob);
    float ret_prior = 0.08f;
    if (sim->self_hp < 0.40f) {
        ret_prior += 0.65f * (0.45f - sim->self_hp) / 0.45f;
        if (g->zones[sim->self_zone].exposure_rating > 0.55f) {
            ret_prior += 0.22f;
        }
    }
    tp_add_candidate(out_cands, &count, TP_INTENT_RETREAT_HEAL, retreat_z, ret_prior);

    /* Normalize priors to sum to 1.0. */
    float sum = 0.0f;
    for (int i = 0; i < count; ++i) sum += out_cands[i].prior;
    if (sum > TP_EPS) {
        for (int i = 0; i < count; ++i) out_cands[i].prior /= sum;
    }
    return count;
}

static int tp_generate_opp_actions(const tp_sim_state_t *sim,
                                   const float *enemy_prob,
                                   const tp_opponent_priors_t *priors,
                                   tp_candidate_t *out_cands) {
    int count = 0;
    float p_hold = 0.25f + (sim->we_hold_obj ? 0.0f : 0.20f);
    float p_exec = 0.20f + 0.35f * priors->rush_tendency;
    float p_refrag = 0.20f + 0.35f * enemy_prob[sim->self_zone];
    float p_flank = 0.15f + 0.25f * (1.0f - priors->rush_tendency);
    float p_save = 0.08f + ((sim->allies_alive >= sim->enemies_alive + 2) ? 0.30f : 0.0f);

    if (sim->obj_zone >= 0) {
        p_exec += 0.20f * priors->zone_attack_bias[sim->obj_zone];
    }

    tp_add_candidate(out_cands, &count, TP_OPP_HOLD_SITE, sim->obj_zone >= 0 ? sim->obj_zone : 0, p_hold);
    tp_add_candidate(out_cands, &count, TP_OPP_EXEC_OBJ, sim->obj_zone >= 0 ? sim->obj_zone : 0, p_exec);
    tp_add_candidate(out_cands, &count, TP_OPP_REFRAG_TRADE, sim->self_zone, p_refrag);
    tp_add_candidate(out_cands, &count, TP_OPP_FLANK_LURK, sim->self_zone, p_flank);
    tp_add_candidate(out_cands, &count, TP_OPP_DISENGAGE_SAVE, 0, p_save);

    float sum = 0.0f;
    for (int i = 0; i < count; ++i) sum += out_cands[i].prior;
    if (sum > TP_EPS) {
        for (int i = 0; i < count; ++i) out_cands[i].prior /= sum;
    }
    return count;
}

/* Forward tactical transition for an ally macro-action. */
static void tp_step_ally(const tp_map_graph_t *g,
                         const tp_opponent_priors_t *priors,
                         const float *enemy_prob,
                         float trade_window_sec,
                         tp_sim_state_t *sim,
                         uint8_t intent,
                         int32_t target_zone) {
    if (target_zone < 0 || target_zone >= g->num_zones) {
        target_zone = sim->self_zone;
    }
    float travel = tp_graph_dist(g, sim->self_zone, target_zone);
    if (travel > 30.0f) travel = 30.0f;

    float dt = tp_maxf(travel, 2.0f);
    sim->time_rem = tp_maxf(0.0f, sim->time_rem - dt);
    sim->last_ally_intent = intent;

    const tp_zone_t *dst = &g->zones[target_zone];
    float enemy_here = enemy_prob[target_zone];
    float self_combat = (0.45f + 0.55f * sim->self_hp) * (0.40f + 0.60f * sim->self_weapon);
    if (sim->self_has_util) self_combat += 0.08f;

    switch ((tp_intent_t)intent) {
        case TP_INTENT_HOLD_ANGLE: {
            sim->self_zone = target_zone;
            float def_adv = 0.14f + 0.24f * dst->cover_rating - 0.12f * dst->exposure_rating;
            float expected_contact = tp_clampf(enemy_here + priors->zone_attack_bias[target_zone] * 0.45f, 0.0f, 1.0f);
            if (sim->we_hold_obj && target_zone == sim->obj_zone) {
                /* Holding post-plant or active hill forces opponent to walk into us. */
                sim->tactical_ev_delta += 0.24f + def_adv;
            } else if (sim->obj_active && !sim->we_hold_obj && target_zone != sim->obj_zone) {
                /* Passively holding away from active bomb/hill loses the objective. */
                sim->tactical_ev_delta -= 0.35f;
            } else {
                sim->tactical_ev_delta += expected_contact * def_adv * (0.6f + 0.4f * self_combat);
            }
            /* In 1v2 clutch with decent HP, holding angle isolates 1v1 duels. */
            if (sim->allies_alive == 1 && sim->enemies_alive == 2 && sim->self_hp >= 0.40f) {
                sim->tactical_ev_delta += 0.22f + 0.15f * dst->cover_rating;
            }
            break;
        }

        case TP_INTENT_PEEK_TRADE: {
            sim->self_zone = target_zone;
            if (sim->contact_ally_zone == target_zone &&
                sim->contact_ally_dist <= trade_window_sec) {
                /* Classic chess-like trade: refragging enemy while they fight ally. */
                float refrag_prob = tp_clampf(0.58f + 0.25f * self_combat, 0.25f, 0.90f);
                sim->enemies_power = tp_maxf(0.0f, sim->enemies_power - refrag_prob * 0.85f);
                if (refrag_prob > 0.55f && sim->enemies_alive > 0) {
                    sim->enemies_alive--;
                }
                sim->self_hp = tp_maxf(0.15f, sim->self_hp - 0.22f * (1.0f - self_combat));
                sim->tactical_ev_delta += 0.38f * refrag_prob;
                sim->contact_ally_zone = -1;
            } else {
                /* Dry peeking without a live trade partner is riskier. */
                float duel_win = tp_clampf(0.36f + 0.32f * self_combat - 0.20f * dst->cover_rating +
                                           0.12f * priors->eco_exploit_factor, 0.15f, 0.80f);
                sim->enemies_power = tp_maxf(0.0f, sim->enemies_power - enemy_here * duel_win * 0.65f);
                sim->self_hp = tp_maxf(0.05f, sim->self_hp - enemy_here * (1.0f - duel_win) * 0.55f);
                sim->tactical_ev_delta += (duel_win - 0.48f) * 0.45f;
            }
            break;
        }

        case TP_INTENT_BAIT_CROSSFIRE: {
            sim->self_zone = target_zone;
            if (sim->nearest_ally_zone >= 0 && sim->nearest_ally_dist <= trade_window_sec * 1.5f) {
                float synergy = 0.26f + 0.22f * dst->cover_rating;
                if (sim->contact_ally_zone >= 0 && sim->contact_ally_dist <= trade_window_sec) {
                    /* If ally is already actively fighting, baiting is slightly slower than immediate refrag. */
                    synergy *= 0.68f;
                }
                if (sim->obj_active && !sim->we_hold_obj && target_zone != sim->obj_zone) {
                    synergy -= 0.32f;
                }
                sim->tactical_ev_delta += synergy;
            } else {
                /* No nearby ally to crossfire with. */
                sim->tactical_ev_delta -= 0.18f;
            }
            break;
        }

        case TP_INTENT_FLANK: {
            sim->self_zone = target_zone;
            float d_obj = (sim->obj_zone >= 0) ? tp_graph_dist(g, target_zone, sim->obj_zone) : 4.0f;
            float surprise = (1.0f - enemy_here) * 0.28f;
            if (dst->flags & TP_ZONE_FLANK) surprise += 0.10f;
            if (sim->obj_active && !sim->we_hold_obj &&
                sim->time_rem < d_obj + sim->action_time + 3.0f) {
                /* Flank burns too much clock during an urgent retake. */
                sim->tactical_ev_delta -= 0.42f;
            } else {
                sim->tactical_ev_delta += surprise * (0.5f + 0.5f * self_combat);
            }
            break;
        }

        case TP_INTENT_ROTATE_OBJ: {
            sim->self_zone = target_zone;
            if (target_zone == sim->obj_zone) {
                if (sim->obj_active && !sim->we_hold_obj) {
                    float margin = sim->time_rem - sim->action_time;
                    if (margin >= 0.0f) {
                        /* Reached objective with time to defuse/contest! */
                        float urgency = tp_clampf(1.0f - margin / 25.0f, 0.25f, 1.0f);
                        sim->tactical_ev_delta += 0.36f + 0.34f * urgency;
                        if (sim->enemies_alive <= sim->allies_alive) {
                            sim->we_hold_obj = 1u;
                        }
                    } else {
                        /* Arrived too late to defuse/capture. */
                        sim->tactical_ev_delta -= 0.38f;
                    }
                } else if (sim->mode == TP_MODE_HARDPOINT || sim->mode == TP_MODE_CTF) {
                    sim->tactical_ev_delta += 0.32f;
                    if (sim->enemies_alive <= sim->allies_alive) {
                        sim->we_hold_obj = 1u;
                    }
                } else if (!sim->is_attacker) {
                    /* Early defensive rotation toward enemy-favored site. */
                    sim->tactical_ev_delta += 0.38f * priors->zone_attack_bias[target_zone];
                } else {
                    sim->tactical_ev_delta += 0.16f;
                }
            } else if (target_zone == sim->alt_obj_zone && !sim->is_attacker && !sim->obj_active) {
                sim->tactical_ev_delta += 0.42f * priors->zone_attack_bias[target_zone];
            } else {
                sim->tactical_ev_delta += 0.05f;
            }
            break;
        }

        case TP_INTENT_SAVE_ECO: {
            sim->self_zone = target_zone;
            sim->self_saved = 1u;
            /* Saving concedes the current round objective in exchange for next-round economy. */
            float d_obj = (sim->obj_zone >= 0) ? tp_graph_dist(g, sim->self_zone, sim->obj_zone) : 8.0f;
            float retake_possible = (sim->time_rem >= d_obj + sim->action_time) ? 1.0f : 0.0f;
            int deficit = sim->enemies_alive - sim->allies_alive;
            if (sim->is_match_point) {
                /* Never save on match point if you lose the match! */
                sim->tactical_ev_delta -= 0.75f;
            } else if ((deficit >= 2 || (sim->obj_active && !sim->we_hold_obj && retake_possible < 0.5f)) &&
                       sim->save_gear_value >= 0.50f) {
                float eco_bonus = 0.48f * sim->save_gear_value + 0.10f * (float)tp_minf((float)deficit, 3.0f);
                if (sim->ally_buy == TP_BUY_ECO) eco_bonus += 0.12f;
                sim->tactical_ev_delta += eco_bonus;
            } else {
                /* Saving a winnable round or cheap pistol is a blunder. */
                sim->tactical_ev_delta -= 0.48f;
            }
            break;
        }

        case TP_INTENT_RETREAT_HEAL: {
            sim->self_zone = target_zone;
            float heal_gain = (sim->self_hp < 0.40f) ? (0.45f - sim->self_hp) : 0.0f;
            sim->self_hp = tp_clampf(sim->self_hp + 0.25f, 0.0f, 1.0f);
            if (heal_gain > 0.05f) {
                sim->tactical_ev_delta += 0.35f * (heal_gain / 0.45f) + 0.14f * dst->cover_rating;
                if (sim->obj_active && !sim->we_hold_obj && sim->time_rem < sim->action_time + 5.0f) {
                    sim->tactical_ev_delta -= 0.28f;
                }
            } else {
                /* Retreating at high HP gives up map control needlessly. */
                sim->tactical_ev_delta -= 0.18f;
            }
            break;
        }

        default:
            break;
    }

    /* Update ally distances from new self_zone. */
    if (sim->nearest_ally_zone >= 0) {
        sim->nearest_ally_dist = tp_graph_dist(g, sim->self_zone, sim->nearest_ally_zone);
    }
    if (sim->contact_ally_zone >= 0) {
        sim->contact_ally_dist = tp_graph_dist(g, sim->self_zone, sim->contact_ally_zone);
    }
}

/* Forward tactical transition for an opponent adversarial counter-move. */
static void tp_step_opp(const tp_map_graph_t *g,
                        int32_t opp_default_target,
                        tp_sim_state_t *sim,
                        uint8_t opp_action) {
    sim->time_rem = tp_maxf(0.0f, sim->time_rem - 2.0f);
    const tp_zone_t *self_zn = &g->zones[sim->self_zone];

    /* If an ally was actively in contact and we did not trade them, opponent wins that duel. */
    if (sim->contact_ally_zone >= 0 && sim->last_ally_intent != TP_INTENT_PEEK_TRADE) {
        sim->allies_power = tp_maxf(0.0f, sim->allies_power - 0.65f);
        if (sim->allies_alive > 1) {
            sim->allies_alive--;
        }
        sim->tactical_ev_delta -= 0.24f;
        sim->contact_ally_zone = -1;
    }

    int32_t opp_target = opp_default_target;

    switch ((enum tp_opp_action)opp_action) {
        case TP_OPP_HOLD_SITE:
            /* Punishes dry-peeking or sitting away from active objective. */
            if (sim->obj_active && !sim->we_hold_obj && sim->self_zone != sim->obj_zone && !sim->self_saved) {
                sim->tactical_ev_delta -= 0.14f;
            }
            break;

        case TP_OPP_EXEC_OBJ:
            /* Opponent pushes target site: holding/crossfiring on it punishes them; empty site loses. */
            if (opp_target >= 0) {
                if (sim->self_zone == opp_target &&
                    (sim->last_ally_intent == TP_INTENT_HOLD_ANGLE ||
                     sim->last_ally_intent == TP_INTENT_BAIT_CROSSFIRE ||
                     sim->last_ally_intent == TP_INTENT_ROTATE_OBJ)) {
                    sim->tactical_ev_delta += 0.18f + 0.10f * self_zn->cover_rating;
                } else if (sim->self_zone != opp_target && !sim->is_attacker && !sim->self_saved) {
                    sim->tactical_ev_delta -= 0.16f;
                }
            }
            break;

        case TP_OPP_REFRAG_TRADE:
            /* Opponent swings to refrag us: punished if we are exposed without cover/trade support. */
            if (!sim->self_saved) {
                float risk = self_zn->exposure_rating * 0.22f;
                if (sim->last_ally_intent == TP_INTENT_RETREAT_HEAL ||
                    sim->last_ally_intent == TP_INTENT_BAIT_CROSSFIRE) {
                    risk *= 0.35f;
                }
                sim->self_hp = tp_maxf(0.05f, sim->self_hp - risk * 0.45f);
                sim->tactical_ev_delta -= risk;
            }
            break;

        case TP_OPP_FLANK_LURK:
            /* Punishes static holding with no cover or over-committing deep. */
            if (sim->last_ally_intent == TP_INTENT_HOLD_ANGLE && self_zn->cover_rating < 0.45f) {
                sim->tactical_ev_delta -= 0.12f;
            } else if (sim->last_ally_intent == TP_INTENT_FLANK) {
                /* Counter-flank duel: slight advantage to higher weapon/HP. */
                sim->tactical_ev_delta += (sim->self_hp * sim->self_weapon - 0.35f) * 0.18f;
            }
            break;

        case TP_OPP_DISENGAGE_SAVE:
            /* Opponent plays time / saves: helps us if we hold obj, hurts if we must retake. */
            if (sim->we_hold_obj) {
                sim->tactical_ev_delta += 0.10f;
            } else if (sim->obj_active && !sim->self_saved) {
                sim->tactical_ev_delta -= 0.08f;
            }
            break;

        default:
            break;
    }
}

/* Leaf evaluation function returning ally advantage in [-1.0, +1.0]. */
static float tp_eval_state(const tp_map_graph_t *g, const tp_sim_state_t *sim) {
    float self_power = sim->self_alive
                           ? ((0.50f + 0.50f * sim->self_hp) * (0.45f + 0.55f * sim->self_weapon))
                           : 0.0f;
    float total_ally = sim->allies_power + self_power;
    float total_enemy = sim->enemies_power;

    /* 1. Material / man-advantage term (chess piece count analog). */
    float mat_diff = (total_ally - total_enemy) / tp_maxf(total_ally + total_enemy, 1.0f);

    /* 2. Objective & clock control term. */
    float obj_term = 0.0f;
    if (sim->self_saved) {
        /* Saved round: concede round value (-0.30) but keep gear value (+0.45 * gear). */
        obj_term = -0.25f + 0.45f * sim->save_gear_value;
    } else if (sim->obj_zone >= 0) {
        float d_obj = tp_graph_dist(g, sim->self_zone, sim->obj_zone);
        if (sim->we_hold_obj) {
            obj_term += 0.28f;
            if (d_obj <= 3.0f) obj_term += 0.10f;
        } else if (sim->obj_active) {
            float margin = sim->time_rem - (d_obj + sim->action_time);
            if (margin < 0.0f) {
                obj_term -= 0.45f;
            } else {
                obj_term -= 0.12f * tp_clampf(d_obj / 12.0f, 0.0f, 1.0f);
            }
        }
    }

    /* 3. Positional cover term. */
    float pos_term = 0.08f * g->zones[sim->self_zone].cover_rating -
                     0.06f * g->zones[sim->self_zone].exposure_rating;

    float raw = 0.55f * mat_diff + 0.35f * obj_term + pos_term + sim->tactical_ev_delta;
    return tanhf(raw * 1.15f);
}

static int32_t tp_alloc_node(tp_planner_t *p, int32_t parent,
                             uint8_t is_opp, uint8_t depth,
                             uint8_t intent, int8_t zone, float prior) {
    if (p->node_count >= TP_MAX_NODES) return -1;
    int32_t idx = (int32_t)p->node_count++;
    tp_mcts_node_t *nd = &p->nodes[idx];
    nd->parent = parent;
    nd->first_child = -1;
    nd->num_children = 0;
    nd->is_opponent_turn = is_opp;
    nd->depth = depth;
    nd->action_intent = intent;
    nd->action_zone = zone;
    nd->visits = 0;
    nd->value_sum = 0.0f;
    nd->prior = prior;
    return idx;
}

static void tp_expand_node(tp_planner_t *p,
                           const tp_map_graph_t *g,
                           const tp_sim_state_t *sim,
                           const float *enemy_prob,
                           const tp_opponent_priors_t *priors,
                           int32_t node_idx) {
    tp_mcts_node_t *nd = &p->nodes[node_idx];
    tp_candidate_t cands[TP_MAX_ACTIONS];
    int n_cands = 0;

    if (!nd->is_opponent_turn) {
        n_cands = tp_generate_ally_actions(g, sim, enemy_prob, priors, p->cfg.trade_window_sec, cands);
    } else {
        n_cands = tp_generate_opp_actions(sim, enemy_prob, priors, cands);
    }

    if (n_cands <= 0) return;
    if (p->node_count + (uint32_t)n_cands > TP_MAX_NODES) {
        n_cands = (int)(TP_MAX_NODES - p->node_count);
    }
    if (n_cands <= 0) return;

    int32_t first = (int32_t)p->node_count;
    uint8_t child_opp = nd->is_opponent_turn ? 0u : 1u;
    uint8_t child_depth = (uint8_t)(nd->depth + 1u);

    for (int i = 0; i < n_cands; ++i) {
        tp_alloc_node(p, node_idx, child_opp, child_depth,
                      cands[i].intent, cands[i].zone, cands[i].prior);
    }
    p->nodes[node_idx].first_child = first;
    p->nodes[node_idx].num_children = (uint16_t)n_cands;
}

static int32_t tp_select_child(tp_planner_t *p, int32_t node_idx) {
    const tp_mcts_node_t *parent = &p->nodes[node_idx];
    if (parent->num_children <= 1u) {
        return parent->first_child;
    }
    float sqrt_parent = sqrtf((float)(parent->visits + 1u));
    float c_puct = p->cfg.c_puct;
    uint8_t opp_turn = parent->is_opponent_turn;

    int32_t best_child = parent->first_child;
    float best_score = -1.0e9f;

    for (uint16_t i = 0; i < parent->num_children; ++i) {
        int32_t cidx = parent->first_child + (int32_t)i;
        const tp_mcts_node_t *ch = &p->nodes[cidx];
        float q = (ch->visits > 0u) ? (ch->value_sum / (float)ch->visits) : 0.0f;
        /* Minimax sign flip: opponent maximizes -Q_ally. */
        float q_perspective = opp_turn ? -q : q;
        float u = c_puct * ch->prior * sqrt_parent / (1.0f + (float)ch->visits);
        float jitter = 1.0e-5f * tp_rng_uniform(&p->rng_state);
        float score = q_perspective + u + jitter;
        if (score > best_score) {
            best_score = score;
            best_child = cidx;
        }
    }
    return best_child;
}

/* Map chosen Tier-2 intent + context into Tier-1 modulation biases. */
static void tp_fill_tier1_modulation(const tp_map_graph_t *g,
                                     const tp_sim_state_t *root_sim,
                                     tp_plan_t *plan) {
    float dist = tp_graph_dist(g, root_sim->self_zone, plan->target_zone);
    float timer_urgency = 0.0f;
    if (root_sim->obj_active && !root_sim->we_hold_obj && root_sim->time_rem > 0.0f) {
        timer_urgency = tp_clampf(1.0f - (root_sim->time_rem - root_sim->action_time) / 25.0f,
                                  0.0f, 1.0f);
    }

    plan->anchor_zone = -1;
    switch (plan->intent) {
        case TP_INTENT_HOLD_ANGLE:
            plan->aggression = 0.32f;
            plan->shot_volume_bias = 0.55f;
            plan->move_urgency = (plan->target_zone == root_sim->self_zone) ? 0.15f : 0.55f;
            break;

        case TP_INTENT_PEEK_TRADE:
            plan->aggression = 0.88f;
            plan->shot_volume_bias = 0.85f;
            plan->move_urgency = (dist > 0.5f) ? 0.80f : 0.50f;
            plan->anchor_zone = root_sim->contact_ally_zone;
            break;

        case TP_INTENT_FLANK:
            plan->aggression = 0.70f;
            plan->shot_volume_bias = 0.25f; /* Trigger discipline while flanking. */
            plan->move_urgency = 0.72f;
            break;

        case TP_INTENT_ROTATE_OBJ:
            plan->aggression = 0.58f + 0.28f * timer_urgency;
            plan->shot_volume_bias = 0.50f + 0.20f * timer_urgency;
            plan->move_urgency = 0.82f + 0.18f * timer_urgency;
            break;

        case TP_INTENT_SAVE_ECO:
            plan->aggression = 0.10f;
            plan->shot_volume_bias = 0.10f;
            plan->move_urgency = 0.85f;
            break;

        case TP_INTENT_BAIT_CROSSFIRE:
            plan->aggression = 0.46f;
            plan->shot_volume_bias = 0.65f;
            plan->move_urgency = 0.28f;
            plan->anchor_zone = root_sim->nearest_ally_zone;
            break;

        case TP_INTENT_RETREAT_HEAL:
            plan->aggression = 0.18f;
            plan->shot_volume_bias = 0.22f;
            plan->move_urgency = 0.88f;
            break;

        default:
            plan->aggression = 0.50f;
            plan->shot_volume_bias = 0.50f;
            plan->move_urgency = 0.50f;
            break;
    }
}

/* -------------------------------------------------------------------------- */
/* Public Planner API                                                         */
/* -------------------------------------------------------------------------- */

void tp_config_default(tp_config_t *cfg) {
    if (!cfg) return;
    cfg->iterations = 128u;
    cfg->max_depth = 4u;
    cfg->c_puct = 1.35f;
    cfg->discount = 0.92f;
    cfg->trade_window_sec = 2.5f;
    cfg->rng_seed = 0x54414354504c414eULL; /* "TACTPLAN" */
}

void tp_planner_init(tp_planner_t *planner, const tp_config_t *cfg) {
    if (!planner) return;
    memset(planner, 0, sizeof(*planner));
    if (cfg) {
        planner->cfg = *cfg;
    } else {
        tp_config_default(&planner->cfg);
    }
    if (planner->cfg.iterations == 0u) planner->cfg.iterations = 128u;
    if (planner->cfg.max_depth == 0u) planner->cfg.max_depth = 4u;
    if (planner->cfg.max_depth > 8u) planner->cfg.max_depth = 8u;
    if (planner->cfg.c_puct <= 0.0f) planner->cfg.c_puct = 1.35f;
    if (planner->cfg.discount <= 0.0f || planner->cfg.discount > 1.0f) {
        planner->cfg.discount = 0.92f;
    }
    if (planner->cfg.trade_window_sec <= 0.0f) {
        planner->cfg.trade_window_sec = 2.5f;
    }
    planner->rng_state = planner->cfg.rng_seed;
    if (s_priors_cache.valid && s_priors_cache.planner == planner) {
        s_priors_cache.valid = 0u;
    }
}

int tp_plan(tp_planner_t *planner,
            const tp_map_graph_t *graph,
            const tp_state_t *state,
            const tp_match_history_t *hist,
            tp_plan_t *out_plan) {
    if (!planner || !graph || !state || !out_plan) return -1;
    if (graph->num_zones <= 0 || graph->num_zones > TP_MAX_ZONES) return -1;

    memset(out_plan, 0, sizeof(*out_plan));
    for (int i = 0; i < TP_INTENT_COUNT; ++i) {
        out_plan->intent_scores[i] = -2.0f;
    }

    uint32_t key_rounds = hist ? hist->total_rounds_seen : 0u;
    uint32_t key_head = hist ? hist->head : 0u;
    uint32_t key_count = hist ? hist->count : 0u;
    uint32_t key_last_id = 0u;
    if (hist && hist->count > 0u) {
        const tp_round_record_t *recent = tp_history_get_recent(hist, 0u);
        if (recent) key_last_id = recent->round_id;
    }
    if (!s_priors_cache.valid ||
        s_priors_cache.planner != planner ||
        s_priors_cache.hist != hist ||
        s_priors_cache.total_rounds_seen != key_rounds ||
        s_priors_cache.head != key_head ||
        s_priors_cache.count != key_count ||
        s_priors_cache.last_round_id != key_last_id ||
        s_priors_cache.num_zones != graph->num_zones) {
        tp_history_compute_priors(hist, graph->num_zones, &s_priors_cache.priors);
        s_priors_cache.valid = 1u;
        s_priors_cache.planner = planner;
        s_priors_cache.hist = hist;
        s_priors_cache.total_rounds_seen = key_rounds;
        s_priors_cache.head = key_head;
        s_priors_cache.count = key_count;
        s_priors_cache.last_round_id = key_last_id;
        s_priors_cache.num_zones = graph->num_zones;
    }
    const tp_opponent_priors_t *priors = &s_priors_cache.priors;

    tp_sim_state_t root_sim;
    float enemy_prob[TP_MAX_ZONES];
    tp_build_sim_state(graph, state, priors, planner->cfg.trade_window_sec, &root_sim, enemy_prob);

    /* Precompute opponent default execute target once per plan. */
    int32_t opp_default_target = root_sim.obj_zone;
    if (!root_sim.obj_active && !root_sim.is_attacker && priors->rounds_sampled > 0u) {
        float best_bias = -1.0f;
        for (int32_t z = 0; z < graph->num_zones; ++z) {
            if (priors->zone_attack_bias[z] > best_bias) {
                best_bias = priors->zone_attack_bias[z];
                opp_default_target = z;
            }
        }
    }

    /* Reset node arena (zero dynamic allocation). */
    planner->node_count = 0u;
    int32_t root_idx = tp_alloc_node(planner, -1, 0u, 0u, TP_INTENT_HOLD_ANGLE,
                                     (int8_t)root_sim.self_zone, 1.0f);
    if (root_idx < 0) return -1;

    tp_expand_node(planner, graph, &root_sim, enemy_prob, priors, root_idx);
    if (planner->nodes[root_idx].num_children == 0u) return -1;

    uint32_t iters = planner->cfg.iterations;
    uint32_t max_depth = planner->cfg.max_depth;

    for (uint32_t it = 0u; it < iters; ++it) {
        tp_sim_state_t sim = root_sim;
        int32_t cur = root_idx;

        /* 1. Selection down the tree via PUCT. */
        while (planner->nodes[cur].num_children > 0u &&
               planner->nodes[cur].depth < max_depth) {
            uint8_t parent_is_opp = planner->nodes[cur].is_opponent_turn;
            int32_t next = tp_select_child(planner, cur);
            const tp_mcts_node_t *ch = &planner->nodes[next];
            if (!parent_is_opp) {
                tp_step_ally(graph, priors, enemy_prob, planner->cfg.trade_window_sec,
                             &sim, ch->action_intent, (int32_t)ch->action_zone);
            } else {
                tp_step_opp(graph, opp_default_target, &sim, ch->action_intent);
            }
            cur = next;
        }

        /* 2. Expansion if leaf is visited and within depth/arena budget. */
        if (planner->nodes[cur].visits > 0u &&
            planner->nodes[cur].depth < max_depth &&
            planner->node_count + TP_MAX_ACTIONS <= TP_MAX_NODES) {
            tp_expand_node(planner, graph, &sim, enemy_prob, priors, cur);
            if (planner->nodes[cur].num_children > 0u) {
                uint8_t parent_is_opp = planner->nodes[cur].is_opponent_turn;
                int32_t next = tp_select_child(planner, cur);
                const tp_mcts_node_t *ch = &planner->nodes[next];
                if (!parent_is_opp) {
                    tp_step_ally(graph, priors, enemy_prob, planner->cfg.trade_window_sec,
                                 &sim, ch->action_intent, (int32_t)ch->action_zone);
                } else {
                    tp_step_opp(graph, opp_default_target, &sim, ch->action_intent);
                }
                cur = next;
            }
        }

        /* 3. Evaluation at leaf. */
        float leaf_val = tp_eval_state(graph, &sim);

        /* 4. Backpropagation with per-ply discount. */
        float v = leaf_val;
        int32_t back = cur;
        while (back >= 0) {
            planner->nodes[back].visits++;
            planner->nodes[back].value_sum += v;
            v *= planner->cfg.discount;
            back = planner->nodes[back].parent;
        }
    }

    /* Select best root child by highest visit count (tie-break by Q-value). */
    const tp_mcts_node_t *root = &planner->nodes[root_idx];
    int32_t best_idx = root->first_child;
    uint32_t best_visits = 0u;
    float best_q = -2.0f;

    for (uint16_t i = 0; i < root->num_children; ++i) {
        int32_t cidx = root->first_child + (int32_t)i;
        const tp_mcts_node_t *ch = &planner->nodes[cidx];
        float q = (ch->visits > 0u) ? (ch->value_sum / (float)ch->visits) : -1.0f;
        if (ch->action_intent < TP_INTENT_COUNT && q > out_plan->intent_scores[ch->action_intent]) {
            out_plan->intent_scores[ch->action_intent] = q;
        }
        if (ch->visits > best_visits ||
            (ch->visits == best_visits && q > best_q)) {
            best_visits = ch->visits;
            best_q = q;
            best_idx = cidx;
        }
    }

    const tp_mcts_node_t *winner = &planner->nodes[best_idx];
    out_plan->intent = (tp_intent_t)winner->action_intent;
    out_plan->target_zone = (int32_t)winner->action_zone;
    out_plan->expected_value = (winner->visits > 0u)
                                   ? (winner->value_sum / (float)winner->visits)
                                   : 0.0f;
    out_plan->confidence = (root->visits > 0u)
                               ? ((float)winner->visits / (float)root->visits)
                               : 0.0f;
    out_plan->iterations_run = iters;
    out_plan->nodes_used = planner->node_count;

    tp_fill_tier1_modulation(graph, &root_sim, out_plan);
    return 0;
}

const char *tp_intent_name(tp_intent_t intent) {
    switch (intent) {
        case TP_INTENT_HOLD_ANGLE:     return "HOLD_ANGLE";
        case TP_INTENT_PEEK_TRADE:     return "PEEK_TRADE";
        case TP_INTENT_FLANK:          return "FLANK";
        case TP_INTENT_ROTATE_OBJ:     return "ROTATE_OBJ";
        case TP_INTENT_SAVE_ECO:       return "SAVE_ECO";
        case TP_INTENT_BAIT_CROSSFIRE: return "BAIT_CROSSFIRE";
        case TP_INTENT_RETREAT_HEAL:   return "RETREAT_HEAL";
        default:                       return "UNKNOWN";
    }
}
