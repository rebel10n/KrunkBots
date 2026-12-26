#define _POSIX_C_SOURCE 200809L

#include "../tactical_planner.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

/* Zone indices for a canonical 8-zone CS2/Krunker tactical map graph. */
enum test_zones {
    Z_ALLY_SPAWN = 0,
    Z_A_SITE     = 1,
    Z_A_SHORT    = 2,
    Z_MID        = 3,
    Z_B_SITE     = 4,
    Z_B_TUNNELS  = 5,
    Z_FLANK_LANE = 6,
    Z_ENEMY_SPAWN = 7
};

static int g_failures = 0;

#define TP_ASSERT(cond, msg) do { \
    if (!(cond)) { \
        fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__, (msg)); \
        g_failures++; \
    } \
} while (0)

static double now_us(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1e6 + (double)ts.tv_nsec * 1e-3;
}

static void build_test_map(tp_map_graph_t *g) {
    tp_graph_init(g);
    /* 0: Ally spawn (safe cover) */
    tp_graph_add_zone(g, TP_ZONE_SPAWN_ALLY | TP_ZONE_COVER, 0.0f, 0.0f, 0.0f, 0.85f, 0.15f);
    /* 1: A-Site */
    tp_graph_add_zone(g, TP_ZONE_OBJ_A | TP_ZONE_COVER, 40.0f, 0.0f, 20.0f, 0.80f, 0.35f);
    /* 2: A-Short choke */
    tp_graph_add_zone(g, TP_ZONE_CHOKE, 30.0f, 0.0f, 45.0f, 0.45f, 0.70f);
    /* 3: Mid */
    tp_graph_add_zone(g, TP_ZONE_MID, 0.0f, 0.0f, 45.0f, 0.35f, 0.80f);
    /* 4: B-Site */
    tp_graph_add_zone(g, TP_ZONE_OBJ_B | TP_ZONE_COVER, -40.0f, 0.0f, 20.0f, 0.82f, 0.30f);
    /* 5: B-Tunnels choke */
    tp_graph_add_zone(g, TP_ZONE_CHOKE, -35.0f, 0.0f, 50.0f, 0.40f, 0.72f);
    /* 6: Flank connector */
    tp_graph_add_zone(g, TP_ZONE_FLANK, -10.0f, 0.0f, 65.0f, 0.55f, 0.40f);
    /* 7: Enemy spawn */
    tp_graph_add_zone(g, TP_ZONE_SPAWN_ENEMY, 0.0f, 0.0f, 90.0f, 0.70f, 0.25f);

    tp_graph_connect(g, Z_ALLY_SPAWN, Z_A_SITE, 3.5f);
    tp_graph_connect(g, Z_ALLY_SPAWN, Z_B_SITE, 3.5f);
    tp_graph_connect(g, Z_ALLY_SPAWN, Z_MID, 4.0f);
    tp_graph_connect(g, Z_A_SITE, Z_A_SHORT, 1.8f);
    tp_graph_connect(g, Z_A_SITE, Z_MID, 3.0f);
    tp_graph_connect(g, Z_A_SHORT, Z_MID, 2.2f);
    tp_graph_connect(g, Z_A_SHORT, Z_ENEMY_SPAWN, 4.5f);
    tp_graph_connect(g, Z_B_SITE, Z_B_TUNNELS, 2.0f);
    tp_graph_connect(g, Z_B_SITE, Z_MID, 3.0f);
    tp_graph_connect(g, Z_B_TUNNELS, Z_FLANK_LANE, 2.5f);
    tp_graph_connect(g, Z_MID, Z_FLANK_LANE, 2.8f);
    tp_graph_connect(g, Z_FLANK_LANE, Z_ENEMY_SPAWN, 3.0f);
    tp_graph_connect(g, Z_B_TUNNELS, Z_ENEMY_SPAWN, 4.0f);

    TP_ASSERT(tp_graph_finalize(g) == 0, "graph finalize succeeds");
}

static void test_graph_distances(const tp_map_graph_t *g) {
    float d_ab = tp_graph_dist(g, Z_A_SITE, Z_B_SITE);
    /* A -> Mid (3.0) -> B (3.0) = 6.0s, faster than A -> Spawn (3.5) -> B (3.5) = 7.0s */
    TP_ASSERT(fabsf(d_ab - 6.0f) < 0.01f, "A-Site to B-Site shortest path is 6.0s via Mid");
    TP_ASSERT(fabsf(tp_graph_dist(g, Z_A_SITE, Z_A_SITE)) < 0.001f, "self distance is 0");
    TP_ASSERT(tp_graph_dist(g, -1, 0) > 1e5f, "out-of-bounds distance returns inf");
}

static void test_history_ring_buffer(void) {
    tp_match_history_t hist;
    tp_history_init(&hist);

    /* Push 40 rounds (> TP_HISTORY_CAP = 32) to verify ring wraparound. */
    for (uint32_t i = 0; i < 40; ++i) {
        tp_round_record_t r;
        memset(&r, 0, sizeof(r));
        r.round_id = i + 1u;
        r.won = (i >= 35u) ? 1u : 0u; /* 5-round ally win streak at end */
        r.outcome = TP_OUTCOME_BOMB_DEFUSE;
        r.ally_buy = TP_BUY_FULL;
        r.enemy_buy = (i >= 36u) ? TP_BUY_ECO : TP_BUY_FULL;
        /* Last 8 rounds: opponent repeatedly rushed B-Site! */
        r.enemy_primary_zone = (i >= 32u) ? Z_B_SITE : Z_A_SITE;
        r.enemy_flank_zone = Z_FLANK_LANE;
        r.enemy_aggression = (i >= 32u) ? 0.90f : 0.30f;
        r.round_duration_sec = (i >= 32u) ? 28.0f : 75.0f;
        r.ally_money_end = 6200;
        r.enemy_money_end_est = (i == 39u) ? 1600 : 4000;
        tp_history_push(&hist, &r);
    }

    TP_ASSERT(hist.count == TP_HISTORY_CAP, "ring buffer caps at TP_HISTORY_CAP");
    TP_ASSERT(hist.total_rounds_seen == 40u, "tracks total_rounds_seen across wrap");
    const tp_round_record_t *latest = tp_history_get_recent(&hist, 0u);
    TP_ASSERT(latest != NULL && latest->round_id == 40u, "age=0 is round 40");
    const tp_round_record_t *oldest = tp_history_get_recent(&hist, TP_HISTORY_CAP - 1u);
    TP_ASSERT(oldest != NULL && oldest->round_id == 9u, "oldest retained is round 9");
    TP_ASSERT(tp_history_get_recent(&hist, TP_HISTORY_CAP) == NULL, "age>=cap returns NULL");

    tp_opponent_priors_t priors;
    tp_history_compute_priors(&hist, 8, &priors);
    TP_ASSERT(priors.zone_attack_bias[Z_B_SITE] > priors.zone_attack_bias[Z_A_SITE] * 1.8f,
              "recency-weighted priors favor B-Site after 8 recent B rushes");
    TP_ASSERT(priors.rush_tendency > 0.70f, "rush tendency reflects recent fast rounds");
    TP_ASSERT(priors.eco_exploit_factor > 0.50f, "detects opponent eco vulnerability");
    TP_ASSERT(priors.consecutive_wins == 5, "tracks 5-round win streak");
    TP_ASSERT(priors.consecutive_losses == 0, "consecutive losses is 0");
}

static void init_base_state(tp_state_t *st) {
    memset(st, 0, sizeof(*st));
    st->mode = TP_MODE_BOMB;
    st->is_attacker = 0u;
    st->self.zone = Z_A_SITE;
    st->self.hp = 100.0f;
    st->self.max_hp = 100.0f;
    st->self.armor = 100.0f;
    st->self.weapon_tier = 1.0f;
    st->self.ammo_frac = 1.0f;
    st->self.has_utility = 1u;
    st->self.alive = 1u;
    st->obj.primary_zone = Z_A_SITE;
    st->obj.secondary_zone = Z_B_SITE;
    st->obj.time_remaining_sec = 45.0f;
    st->obj.action_time_sec = 5.0f;
    st->eco.round_number = 8;
    st->eco.max_rounds = 24;
    st->eco.ally_score = 4;
    st->eco.enemy_score = 3;
    st->eco.ally_money = 4500;
    st->eco.enemy_money_est = 4500;
    st->eco.ally_buy = TP_BUY_FULL;
    st->eco.enemy_buy_est = TP_BUY_FULL;
    st->eco.save_gear_value = 0.85f;
}

static void make_scenario_crossfire_trade(tp_state_t *st) {
    init_base_state(st);
    st->self.zone = Z_A_SITE;
    /* Teammate is actively fighting at A-Short (1.8s away, within 2.5s trade window). */
    st->ally_count = 1;
    st->allies[0].zone = Z_A_SHORT;
    st->allies[0].hp = 55.0f;
    st->allies[0].max_hp = 100.0f;
    st->allies[0].weapon_tier = 1.0f;
    st->allies[0].in_contact = 1u;
    st->allies[0].alive = 1u;

    st->enemy_count = 2;
    st->enemies[0].last_seen_zone = Z_A_SHORT;
    st->enemies[0].time_since_seen_sec = 0.2f;
    st->enemies[0].estimated_hp = 80.0f;
    st->enemies[0].weapon_tier = 1.0f;
    st->enemies[0].confirmed = 1u;
    st->enemies[0].alive = 1u;

    st->enemies[1].last_seen_zone = Z_MID;
    st->enemies[1].time_since_seen_sec = 4.0f;
    st->enemies[1].estimated_hp = 100.0f;
    st->enemies[1].weapon_tier = 1.0f;
    st->enemies[1].confirmed = 0u;
    st->enemies[1].alive = 1u;
}

static void make_scenario_eco_save(tp_state_t *st) {
    init_base_state(st);
    st->self.zone = Z_A_SITE;
    st->self.hp = 72.0f;
    st->self.weapon_tier = 1.0f; /* Expensive AWP/rifle */
    st->ally_count = 0;          /* 1v4 */
    st->enemy_count = 4;
    for (int i = 0; i < 4; ++i) {
        st->enemies[i].last_seen_zone = (i < 3) ? Z_B_SITE : Z_B_TUNNELS;
        st->enemies[i].time_since_seen_sec = 1.5f;
        st->enemies[i].estimated_hp = 95.0f;
        st->enemies[i].weapon_tier = 1.0f;
        st->enemies[i].confirmed = 1u;
        st->enemies[i].alive = 1u;
    }
    st->obj.primary_zone = Z_B_SITE;
    st->obj.planted_or_active = 1u;
    st->obj.we_hold_obj = 0u;
    st->obj.time_remaining_sec = 9.0f; /* Travel 6s + 5s defuse = 11s > 9s! */
    st->obj.action_time_sec = 5.0f;
    st->eco.ally_money = 1900;
    st->eco.save_gear_value = 0.95f;
}

static void make_scenario_late_rotate(tp_state_t *st) {
    init_base_state(st);
    st->self.zone = Z_A_SITE;
    st->ally_count = 1;
    st->allies[0].zone = Z_B_SITE;
    st->allies[0].hp = 90.0f;
    st->allies[0].max_hp = 100.0f;
    st->allies[0].weapon_tier = 1.0f;
    st->allies[0].in_contact = 0u;
    st->allies[0].alive = 1u;

    st->enemy_count = 2;
    st->enemies[0].last_seen_zone = Z_B_SITE;
    st->enemies[0].time_since_seen_sec = 1.0f;
    st->enemies[0].estimated_hp = 85.0f;
    st->enemies[0].weapon_tier = 1.0f;
    st->enemies[0].confirmed = 1u;
    st->enemies[0].alive = 1u;

    st->enemies[1].last_seen_zone = Z_B_TUNNELS;
    st->enemies[1].time_since_seen_sec = 2.0f;
    st->enemies[1].estimated_hp = 100.0f;
    st->enemies[1].weapon_tier = 1.0f;
    st->enemies[1].confirmed = 1u;
    st->enemies[1].alive = 1u;

    st->obj.primary_zone = Z_B_SITE;
    st->obj.planted_or_active = 1u;
    st->obj.we_hold_obj = 0u;
    st->obj.time_remaining_sec = 16.0f; /* Travel 6s + 5s defuse = 11s <= 16s! */
    st->obj.action_time_sec = 5.0f;
}

static void make_scenario_clutch_1v2(tp_state_t *st) {
    init_base_state(st);
    st->is_attacker = 1u; /* Post-plant 1v2 clutch on A-Site */
    st->self.zone = Z_A_SITE;
    st->self.hp = 88.0f;
    st->self.weapon_tier = 1.0f;
    st->ally_count = 0;
    st->enemy_count = 2;

    st->enemies[0].last_seen_zone = Z_MID;
    st->enemies[0].time_since_seen_sec = 3.0f;
    st->enemies[0].estimated_hp = 90.0f;
    st->enemies[0].weapon_tier = 1.0f;
    st->enemies[0].confirmed = 0u;
    st->enemies[0].alive = 1u;

    st->enemies[1].last_seen_zone = Z_ALLY_SPAWN;
    st->enemies[1].time_since_seen_sec = 5.0f;
    st->enemies[1].estimated_hp = 100.0f;
    st->enemies[1].weapon_tier = 1.0f;
    st->enemies[1].confirmed = 0u;
    st->enemies[1].alive = 1u;

    st->obj.primary_zone = Z_A_SITE;
    st->obj.planted_or_active = 1u;
    st->obj.we_hold_obj = 1u;
    st->obj.time_remaining_sec = 22.0f;
    st->obj.action_time_sec = 5.0f;
}

typedef struct bench_result {
    const char *name;
    tp_plan_t last_plan;
    double mean_us;
    double min_us;
    double max_us;
} bench_result_t;

static void run_bench(const char *name,
                      tp_planner_t *planner,
                      const tp_map_graph_t *g,
                      const tp_state_t *st,
                      const tp_match_history_t *hist,
                      int runs,
                      bench_result_t *out) {
    memset(out, 0, sizeof(*out));
    out->name = name;
    out->min_us = 1e9;
    out->max_us = 0.0;
    double sum = 0.0;

    /* Warmup */
    for (int i = 0; i < 16; ++i) {
        tp_plan(planner, g, st, hist, &out->last_plan);
    }

    for (int i = 0; i < runs; ++i) {
        double t0 = now_us();
        int rc = tp_plan(planner, g, st, hist, &out->last_plan);
        double dt = now_us() - t0;
        if (rc != 0) {
            fprintf(stderr, "FAIL: tp_plan returned %d in %s\n", rc, name);
            g_failures++;
            return;
        }
        sum += dt;
        if (dt < out->min_us) out->min_us = dt;
        if (dt > out->max_us) out->max_us = dt;
    }
    out->mean_us = sum / (double)runs;
}

int main(void) {
    tp_map_graph_t g;
    build_test_map(&g);
    test_graph_distances(&g);
    test_history_ring_buffer();

    tp_config_t cfg;
    tp_config_default(&cfg);
    tp_planner_t planner;
    tp_planner_init(&planner, &cfg);

    /* 1. Crossfire Trade scenario */
    tp_state_t s_trade;
    make_scenario_crossfire_trade(&s_trade);
    bench_result_t b_trade;
    run_bench("crossfire_trade", &planner, &g, &s_trade, NULL, 500, &b_trade);
    TP_ASSERT(b_trade.last_plan.intent == TP_INTENT_PEEK_TRADE,
              "crossfire_trade selects PEEK_TRADE when ally is in contact within trade window");
    TP_ASSERT(b_trade.last_plan.target_zone == Z_A_SHORT,
              "crossfire_trade targets ally contact zone (A-Short)");
    TP_ASSERT(b_trade.last_plan.aggression >= 0.75f && b_trade.last_plan.shot_volume_bias >= 0.75f,
              "crossfire_trade emits high aggression and shot_volume_bias");

    /* 2. Eco / Save Round scenario */
    tp_state_t s_save;
    make_scenario_eco_save(&s_save);
    bench_result_t b_save;
    run_bench("eco_save_round", &planner, &g, &s_save, NULL, 500, &b_save);
    TP_ASSERT(b_save.last_plan.intent == TP_INTENT_SAVE_ECO,
              "eco_save_round selects SAVE_ECO in unwinnable 1v4 with high gear value");
    TP_ASSERT(b_save.last_plan.aggression <= 0.20f && b_save.last_plan.shot_volume_bias <= 0.20f,
              "eco_save_round emits stealth/low aggression bias");

    /* 2b. Match-point override must NOT save */
    tp_state_t s_mp = s_save;
    s_mp.eco.enemy_score = 12; /* Match point in MR12 (max_rounds=24) */
    s_mp.obj.time_remaining_sec = 18.0f;
    tp_plan_t p_mp;
    TP_ASSERT(tp_plan(&planner, &g, &s_mp, NULL, &p_mp) == 0, "match point plan succeeds");
    TP_ASSERT(p_mp.intent != TP_INTENT_SAVE_ECO, "match point forbids SAVE_ECO");

    /* 3. Late-Round Rotate scenario */
    tp_state_t s_rot;
    make_scenario_late_rotate(&s_rot);
    bench_result_t b_rot;
    run_bench("late_round_rotate", &planner, &g, &s_rot, NULL, 500, &b_rot);
    TP_ASSERT(b_rot.last_plan.intent == TP_INTENT_ROTATE_OBJ,
              "late_round_rotate selects ROTATE_OBJ when bomb planted on B with feasible timer");
    TP_ASSERT(b_rot.last_plan.target_zone == Z_B_SITE,
              "late_round_rotate targets B-Site");
    TP_ASSERT(b_rot.last_plan.move_urgency >= 0.80f,
              "late_round_rotate emits high move_urgency");

    /* 4. 1v2 Clutch scenario */
    tp_state_t s_clutch;
    make_scenario_clutch_1v2(&s_clutch);
    bench_result_t b_clutch;
    run_bench("clutch_1v2", &planner, &g, &s_clutch, NULL, 500, &b_clutch);
    TP_ASSERT(b_clutch.last_plan.intent == TP_INTENT_HOLD_ANGLE,
              "clutch_1v2 post-plant selects HOLD_ANGLE to isolate 1v1 duels");
    TP_ASSERT(b_clutch.last_plan.target_zone == Z_A_SITE,
              "clutch_1v2 anchors A-Site");
    TP_ASSERT(b_clutch.last_plan.expected_value >= -1.0f && b_clutch.last_plan.expected_value <= 1.0f,
              "expected_value bounded in [-1, 1]");

    /* 4b. Low-HP exposed retreat */
    tp_state_t s_lowhp;
    init_base_state(&s_lowhp);
    s_lowhp.self.zone = Z_MID; /* High exposure (0.80), low cover (0.35) */
    s_lowhp.self.hp = 18.0f;
    s_lowhp.ally_count = 0;
    s_lowhp.enemy_count = 2;
    s_lowhp.enemies[0].last_seen_zone = Z_MID;
    s_lowhp.enemies[0].confirmed = 1u;
    s_lowhp.enemies[0].alive = 1u;
    s_lowhp.enemies[0].estimated_hp = 100.0f;
    s_lowhp.enemies[0].weapon_tier = 1.0f;
    s_lowhp.enemies[1].last_seen_zone = Z_A_SHORT;
    s_lowhp.enemies[1].confirmed = 1u;
    s_lowhp.enemies[1].alive = 1u;
    s_lowhp.enemies[1].estimated_hp = 100.0f;
    s_lowhp.enemies[1].weapon_tier = 1.0f;
    tp_plan_t p_lowhp;
    TP_ASSERT(tp_plan(&planner, &g, &s_lowhp, NULL, &p_lowhp) == 0, "low-HP plan succeeds");
    TP_ASSERT(p_lowhp.intent == TP_INTENT_RETREAT_HEAL,
              "exposed low-HP bot selects RETREAT_HEAL");

    /* 5. Multi-round history adaptation: repeated B-Site rushes shift CT anchor */
    tp_match_history_t hist_b;
    tp_history_init(&hist_b);
    for (uint32_t i = 0; i < 6u; ++i) {
        tp_round_record_t r;
        memset(&r, 0, sizeof(r));
        r.round_id = i + 1u;
        r.won = 0u;
        r.outcome = TP_OUTCOME_BOMB_DETONATE;
        r.ally_buy = TP_BUY_FULL;
        r.enemy_buy = TP_BUY_FULL;
        r.enemy_primary_zone = Z_B_SITE;
        r.enemy_flank_zone = Z_FLANK_LANE;
        r.enemy_aggression = 0.92f;
        r.round_duration_sec = 30.0f;
        tp_history_push(&hist_b, &r);
    }
    tp_state_t s_adapt;
    init_base_state(&s_adapt);
    s_adapt.self.zone = Z_MID;
    s_adapt.obj.primary_zone = Z_A_SITE;
    s_adapt.obj.secondary_zone = Z_B_SITE;
    /* Even 3v3 early round (allies on A and Spawn, enemies unspotted). */
    s_adapt.ally_count = 2;
    s_adapt.allies[0].zone = Z_A_SITE;
    s_adapt.allies[0].hp = 100.0f;
    s_adapt.allies[0].max_hp = 100.0f;
    s_adapt.allies[0].weapon_tier = 1.0f;
    s_adapt.allies[0].alive = 1u;
    s_adapt.allies[1].zone = Z_ALLY_SPAWN;
    s_adapt.allies[1].hp = 100.0f;
    s_adapt.allies[1].max_hp = 100.0f;
    s_adapt.allies[1].weapon_tier = 1.0f;
    s_adapt.allies[1].alive = 1u;
    s_adapt.enemy_count = 3;
    for (int i = 0; i < 3; ++i) {
        s_adapt.enemies[i].last_seen_zone = -1; /* Unspotted early round */
        s_adapt.enemies[i].alive = 1u;
        s_adapt.enemies[i].estimated_hp = 100.0f;
        s_adapt.enemies[i].weapon_tier = 1.0f;
    }
    tp_plan_t p_adapt;
    TP_ASSERT(tp_plan(&planner, &g, &s_adapt, &hist_b, &p_adapt) == 0, "history adapt plan succeeds");
    TP_ASSERT(p_adapt.intent == TP_INTENT_ROTATE_OBJ && p_adapt.target_zone == Z_B_SITE,
              "multi-round B-rush history shifts early CT plan to ROTATE_OBJ B-Site");

    /* 6. Krunker Hardpoint mode test */
    tp_state_t s_hp;
    init_base_state(&s_hp);
    s_hp.mode = TP_MODE_HARDPOINT;
    s_hp.self.zone = Z_ALLY_SPAWN;
    s_hp.obj.primary_zone = Z_MID;
    s_hp.obj.planted_or_active = 1u;
    s_hp.obj.we_hold_obj = 0u;
    s_hp.obj.time_remaining_sec = 25.0f;
    s_hp.obj.action_time_sec = 2.0f;
    s_hp.enemy_count = 1;
    s_hp.enemies[0].last_seen_zone = Z_MID;
    s_hp.enemies[0].confirmed = 1u;
    s_hp.enemies[0].alive = 1u;
    s_hp.enemies[0].estimated_hp = 100.0f;
    s_hp.enemies[0].weapon_tier = 0.8f;
    tp_plan_t p_hp;
    TP_ASSERT(tp_plan(&planner, &g, &s_hp, NULL, &p_hp) == 0, "hardpoint plan succeeds");
    TP_ASSERT(p_hp.intent == TP_INTENT_ROTATE_OBJ && p_hp.target_zone == Z_MID,
              "Krunker Hardpoint rotates to active hill (Mid)");

    /* Latency budget checks (< 1000 us/plan; 4 Hz budget is 250,000 us) */
    bench_result_t *benches[4] = { &b_trade, &b_save, &b_rot, &b_clutch };
    printf("Tactical Planner MCTS Benchmark (iterations=%u, max_depth=%u, runs=500)\n",
           cfg.iterations, cfg.max_depth);
    printf("%-18s | %-15s | zone | EV     | conf | nodes | mean_us | min_us | max_us\n",
           "scenario", "intent");
    printf("-------------------+-----------------+------+--------+------+-------+---------+--------+--------\n");
    for (int i = 0; i < 4; ++i) {
        const bench_result_t *b = benches[i];
        printf("%-18s | %-15s | %4d | %+5.2f | %4.2f | %5u | %7.2f | %6.2f | %6.2f\n",
               b->name,
               tp_intent_name(b->last_plan.intent),
               b->last_plan.target_zone,
               b->last_plan.expected_value,
               b->last_plan.confidence,
               b->last_plan.nodes_used,
               b->mean_us,
               b->min_us,
               b->max_us);
        TP_ASSERT(b->mean_us < 1000.0, "mean search latency < 1000 us/plan");
    }

    if (g_failures == 0) {
        printf("\nALL TESTS PASSED (0 failures)\n");
        return 0;
    }
    fprintf(stderr, "\nTESTS FAILED (%d failures)\n", g_failures);
    return 1;
}
