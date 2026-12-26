#define _POSIX_C_SOURCE 200809L

#include "../kn_match_memory.h"

#include <assert.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include <time.h>

static uint64_t now_ns(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * 1000000000ULL + (uint64_t)ts.tv_nsec;
}

static size_t count_nonzero_bytes(const void *ptr, size_t len) {
    const unsigned char *p = (const unsigned char *)ptr;
    size_t nz = 0u;
    for (size_t i = 0; i < len; ++i) {
        if (p[i] != 0u) {
            nz += 1u;
        }
    }
    return nz;
}

static void test_opponent_learning_and_threats(void) {
    kn_match_memory_t mem;
    kn_mm_init(&mem, 42u);
    kn_mm_begin_match(&mem, 1001u, 1000u);

    assert(kn_mm_is_match_active(&mem) == 1);
    assert(kn_mm_match_id(&mem) == 1001u);

    /* Player A: very dangerous sniper dominating lane 3. */
    uint64_t uid_a = 0xAAA1001ULL;
    assert(kn_mm_on_player_join(&mem, uid_a, 1010u) != NULL);
    for (int i = 0; i < 5; ++i) {
        assert(kn_mm_record_sighting(&mem, uid_a, 10.0f + (float)i, 2.0f, -5.0f,
                                     1.5f, 0.0f, -0.5f,
                                     3u, 1u, 2u, 1020u + (uint64_t)i * 10u) == 0);
    }
    assert(kn_mm_record_sighting(&mem, uid_a, 20.0f, 2.0f, -8.0f,
                                 2.0f, 0.0f, -1.0f,
                                 7u, 1u, 2u, 1100u) == 0);
    assert(kn_mm_record_peek(&mem, uid_a, 0.90f, 1110u) == 0);
    assert(kn_mm_record_peek(&mem, uid_a, 0.85f, 1120u) == 0);
    assert(kn_mm_record_reaction(&mem, uid_a, 130.0f, 1130u) == 0);
    assert(kn_mm_record_reaction(&mem, uid_a, 150.0f, 1140u) == 0);
    for (int i = 0; i < 8; ++i) {
        assert(kn_mm_record_shot(&mem, uid_a, 1, 1150u + (uint64_t)i) == 0);
    }
    assert(kn_mm_record_shot(&mem, uid_a, 0, 1160u) == 0);
    assert(kn_mm_record_shot(&mem, uid_a, 0, 1161u) == 0);
    assert(kn_mm_record_combat_outcome(&mem, uid_a, 1, 1200u) == 0);
    assert(kn_mm_record_combat_outcome(&mem, uid_a, 1, 1250u) == 0);
    assert(kn_mm_record_combat_outcome(&mem, uid_a, 1, 1300u) == 0);

    /* Player B: passive low-accuracy player in lane 9. */
    uint64_t uid_b = 0xBBB2002ULL;
    assert(kn_mm_on_player_join(&mem, uid_b, 1015u) != NULL);
    assert(kn_mm_record_sighting(&mem, uid_b, -30.0f, 0.0f, 12.0f,
                                 0.0f, 0.0f, 0.5f,
                                 9u, 4u, 5u, 1050u) == 0);
    assert(kn_mm_record_peek(&mem, uid_b, 0.10f, 1060u) == 0);
    assert(kn_mm_record_reaction(&mem, uid_b, 650.0f, 1070u) == 0);
    for (int i = 0; i < 10; ++i) {
        assert(kn_mm_record_shot(&mem, uid_b, (i == 0) ? 1 : 0, 1080u + (uint64_t)i) == 0);
    }
    assert(kn_mm_record_combat_outcome(&mem, uid_b, 0, 1095u) == 0);
    assert(kn_mm_record_combat_outcome(&mem, uid_b, 0, 1099u) == 0);

    const kn_mm_opponent_t *opp_a = kn_mm_find_opponent(&mem, uid_a);
    const kn_mm_opponent_t *opp_b = kn_mm_find_opponent(&mem, uid_b);
    assert(opp_a != NULL && opp_b != NULL);

    assert(opp_a->sightings == 6u);
    assert(opp_a->zone_visits[3] == 5u);
    assert(opp_a->zone_visits[7] == 1u);
    assert(kn_mm_opponent_top_zone(opp_a) == 3u);
    assert(opp_a->preferred_weapon == 1u);
    assert(opp_a->preferred_class == 2u);
    assert(fabsf(opp_a->hit_rate - 0.8f) < 1e-5f);
    assert(opp_a->kills_on_bot == 3u);
    assert(opp_a->deaths_to_bot == 0u);
    assert(opp_a->last_x == 20.0f && opp_a->last_vx == 2.0f);
    assert(opp_a->reaction_time_ms_ema > 130.0f && opp_a->reaction_time_ms_ema < 145.0f);
    assert(opp_a->danger_score > opp_b->danger_score);

    const kn_mm_opponent_t *threats[4];
    size_t n = kn_mm_query_active_threats(&mem, threats, 4u);
    assert(n == 2u);
    assert(threats[0]->player_uid == uid_a);
    assert(threats[1]->player_uid == uid_b);
    assert(kn_mm_top_threat(&mem)->player_uid == uid_a);

    kn_mm_end_match(&mem);
}

static void test_leave_rejoin_lifecycle(void) {
    kn_match_memory_t mem;
    kn_mm_init(&mem, 7u);
    kn_mm_begin_match(&mem, 2001u, 5000u);

    uint64_t uid_a = 0x1111ULL;
    uint64_t uid_b = 0x2222ULL;

    assert(kn_mm_on_player_join(&mem, uid_a, 5010u) != NULL);
    assert(kn_mm_on_player_join(&mem, uid_b, 5010u) != NULL);

    /* Train strong profile on uid_a. */
    assert(kn_mm_record_sighting(&mem, uid_a, 12.0f, 3.0f, 4.0f, 1.0f, 0.0f, 0.0f,
                                 5u, 2u, 1u, 5100u) == 0);
    assert(kn_mm_record_reaction(&mem, uid_a, 120.0f, 5110u) == 0);
    assert(kn_mm_record_peek(&mem, uid_a, 0.95f, 5120u) == 0);
    assert(kn_mm_record_shot(&mem, uid_a, 1, 5130u) == 0);
    assert(kn_mm_record_shot(&mem, uid_a, 1, 5135u) == 0);
    assert(kn_mm_record_combat_outcome(&mem, uid_a, 1, 5140u) == 0);

    float saved_danger = kn_mm_find_opponent(&mem, uid_a)->danger_score;
    float saved_rt = kn_mm_find_opponent(&mem, uid_a)->reaction_time_ms_ema;
    float saved_peek = kn_mm_find_opponent(&mem, uid_a)->peek_aggression_ema;

    assert(kn_mm_top_threat(&mem)->player_uid == uid_a);
    assert(mem.active_opponents == 2u);
    assert(mem.departed_opponents == 0u);

    /* uid_a leaves: excluded from active queries, retained as DEPARTED. */
    assert(kn_mm_on_player_leave(&mem, uid_a, 5500u) == 0);
    assert(mem.active_opponents == 1u);
    assert(mem.departed_opponents == 1u);
    assert(kn_mm_find_opponent(&mem, uid_a) == NULL);

    const kn_mm_opponent_t *departed_view = kn_mm_find_opponent_any(&mem, uid_a);
    assert(departed_view != NULL);
    assert(departed_view->state == KN_MM_PLAYER_DEPARTED);
    assert(departed_view->departed_ms == 5500u);

    const kn_mm_opponent_t *threats[4];
    size_t n = kn_mm_query_active_threats(&mem, threats, 4u);
    assert(n == 1u);
    assert(threats[0]->player_uid == uid_b);
    assert(kn_mm_top_threat(&mem)->player_uid == uid_b);

    /* Stale sighting after leave must NOT auto-restore DEPARTED player or bump rejoin_count. */
    assert(kn_mm_record_sighting(&mem, uid_a, 15.0f, 3.0f, 4.0f, 0.0f, 0.0f, 0.0f,
                                 5u, 2u, 1u, 5600u) == -1);
    assert(mem.active_opponents == 1u);
    assert(mem.departed_opponents == 1u);
    assert(kn_mm_find_opponent(&mem, uid_a) == NULL);
    departed_view = kn_mm_find_opponent_any(&mem, uid_a);
    assert(departed_view != NULL);
    assert(departed_view->state == KN_MM_PLAYER_DEPARTED);
    assert(departed_view->rejoin_count == 0u);
    assert(departed_view->sightings == 1u);

    /* uid_a rejoins the SAME match: full learned profile restored immediately! */
    kn_mm_opponent_t *restored = kn_mm_on_player_join(&mem, uid_a, 6000u);
    assert(restored != NULL);
    assert(restored->state == KN_MM_PLAYER_ACTIVE);
    assert(restored->rejoin_count == 1u);
    assert(restored->kills_on_bot == 1u);
    assert(restored->zone_visits[5] == 1u);
    assert(restored->preferred_weapon == 2u);
    assert(fabsf(restored->danger_score - saved_danger) < 1e-6f);
    assert(fabsf(restored->reaction_time_ms_ema - saved_rt) < 1e-6f);
    assert(fabsf(restored->peek_aggression_ema - saved_peek) < 1e-6f);
    assert(mem.active_opponents == 2u);
    assert(mem.departed_opponents == 0u);
    assert(kn_mm_top_threat(&mem)->player_uid == uid_a);

    /* Second leave + rejoin cycle. */
    assert(kn_mm_on_player_leave(&mem, uid_a, 6100u) == 0);
    restored = kn_mm_on_player_join(&mem, uid_a, 6200u);
    assert(restored != NULL && restored->rejoin_count == 2u);

    kn_mm_end_match(&mem);
}

static void test_match_purge_and_zero_carryover(void) {
    kn_match_memory_t mem;
    kn_mm_init(&mem, 99u);

    /* Inactive match rejects operations. */
    assert(kn_mm_on_player_join(&mem, 0x555ULL, 100u) == NULL);
    uint64_t obs_key = kn_mm_spatial_key(32.0f, 0.0f, -16.0f, 7u);
    assert(kn_mm_record_obstacle_event(&mem, obs_key, KN_MM_OBS_STUCK,
                                       32.0f, 0.0f, -16.0f, 100u) == -1);

    /* Populate match 3001. */
    kn_mm_begin_match(&mem, 3001u, 1000u);
    uint64_t uid = 0xDEAD0001ULL;
    assert(kn_mm_record_sighting(&mem, uid, 5.0f, 1.0f, 2.0f, 0.0f, 0.0f, 0.0f,
                                 4u, 3u, 1u, 1010u) == 0);
    assert(kn_mm_record_combat_outcome(&mem, uid, 1, 1020u) == 0);
    assert(kn_mm_record_obstacle_event(&mem, obs_key, KN_MM_OBS_DEATH_SPOT,
                                       32.0f, 0.0f, -16.0f, 1030u) == 0);
    assert(kn_mm_find_opponent(&mem, uid) != NULL);
    assert(kn_mm_find_obstacle(&mem, obs_key) != NULL);

    /* End match: prove 100% byte-level secure wipe of opponent & obstacle banks. */
    kn_mm_end_match(&mem);
    assert(kn_mm_is_match_active(&mem) == 0);
    assert(kn_mm_match_id(&mem) == 0u);
    assert(mem.active_opponents == 0u);
    assert(mem.departed_opponents == 0u);
    assert(mem.occupied_opponents == 0u);
    assert(mem.occupied_obstacles == 0u);
    assert(mem.matches_completed == 1u);
    assert(mem.bot_id == 99u);
    assert(count_nonzero_bytes(mem.opponents, sizeof(mem.opponents)) == 0u);
    assert(count_nonzero_bytes(mem.obstacles, sizeof(mem.obstacles)) == 0u);

    /* Begin match 3002: same player_uid starts completely fresh (zero carryover). */
    kn_mm_begin_match(&mem, 3002u, 9000u);
    kn_mm_opponent_t *fresh = kn_mm_on_player_join(&mem, uid, 9010u);
    assert(fresh != NULL);
    assert(fresh->rejoin_count == 0u);
    assert(fresh->sightings == 0u);
    assert(fresh->kills_on_bot == 0u);
    assert(fresh->zone_visits[4] == 0u);
    assert(kn_mm_find_obstacle(&mem, obs_key) == NULL);
    assert(kn_mm_query_hazard_score(&mem, 32.0f, 0.0f, -16.0f, 7u) == 0.0f);

    /* Direct begin_match while active also wipes prior match state completely. */
    assert(kn_mm_record_combat_outcome(&mem, uid, 1, 9020u) == 0);
    kn_mm_begin_match(&mem, 3003u, 15000u);
    assert(kn_mm_find_opponent_any(&mem, uid) == NULL);
    assert(mem.matches_completed == 2u);

    kn_mm_end_match(&mem);
    assert(count_nonzero_bytes(mem.opponents, sizeof(mem.opponents)) == 0u);
    assert(count_nonzero_bytes(mem.obstacles, sizeof(mem.obstacles)) == 0u);
}

static void test_obstacle_memory(void) {
    kn_match_memory_t mem;
    kn_mm_init(&mem, 11u);
    kn_mm_begin_match(&mem, 4001u, 100u);

    uint64_t k_stuck = kn_mm_spatial_key(10.0f, 0.0f, 10.0f, 1u);
    uint64_t k_block = kn_mm_spatial_key(64.0f, 0.0f, 10.0f, 2u);
    uint64_t k_death = kn_mm_spatial_key(-48.0f, 0.0f, 80.0f, 3u);

    assert(kn_mm_record_obstacle_event(&mem, k_stuck, KN_MM_OBS_STUCK,
                                       10.0f, 0.0f, 10.0f, 200u) == 0);
    assert(kn_mm_record_obstacle_event(&mem, k_block, KN_MM_OBS_BLOCKED_SHOT,
                                       64.0f, 0.0f, 10.0f, 210u) == 0);
    assert(kn_mm_record_obstacle_event(&mem, k_death, KN_MM_OBS_DEATH_SPOT,
                                       -48.0f, 0.0f, 80.0f, 220u) == 0);
    assert(kn_mm_record_obstacle_event(&mem, k_death, KN_MM_OBS_DEATH_SPOT,
                                       -47.0f, 0.0f, 81.0f, 230u) == 0);

    const kn_mm_obstacle_t *obs_d = kn_mm_find_obstacle(&mem, k_death);
    assert(obs_d != NULL);
    assert(obs_d->death_spots == 2u);
    assert(obs_d->stuck_events == 0u);
    assert(obs_d->blocked_shots == 0u);

    float s_death = kn_mm_query_hazard_score(&mem, -48.0f, 0.0f, 80.0f, 3u);
    float s_stuck = kn_mm_query_hazard_score(&mem, 10.0f, 0.0f, 10.0f, 1u);
    float s_block = kn_mm_query_hazard_score(&mem, 64.0f, 0.0f, 10.0f, 2u);
    float s_empty = kn_mm_query_hazard_score(&mem, 500.0f, 0.0f, 500.0f, 9u);

    assert(s_death > s_stuck);
    assert(s_stuck > s_block);
    assert(s_block > 0.0f);
    assert(s_empty == 0.0f);

    const kn_mm_obstacle_t *hazards[4];
    size_t n = kn_mm_query_top_hazards(&mem, hazards, 4u);
    assert(n == 3u);
    assert(hazards[0]->spatial_key == k_death);
    assert(hazards[1]->spatial_key == k_stuck);
    assert(hazards[2]->spatial_key == k_block);

    kn_mm_end_match(&mem);
}

static void test_bounded_ram_and_churn(void) {
    /* Bounded RAM invariant: fixed-size struct, well under 128 KB per bot. */
    assert(sizeof(kn_match_memory_t) < 131072u);

    kn_match_memory_t mem;
    kn_mm_init(&mem, 55u);
    kn_mm_begin_match(&mem, 5001u, 1000u);

    /* Fill table with players, mark half as departed, then overflow capacity. */
    for (uint64_t i = 1u; i <= KN_MM_OPPONENT_CAP; ++i) {
        assert(kn_mm_on_player_join(&mem, 10000u + i, 1000u + i) != NULL);
        if (i <= 32u) {
            assert(kn_mm_on_player_leave(&mem, 10000u + i, 2000u + i) == 0);
        }
    }
    assert(mem.occupied_opponents == KN_MM_OPPONENT_CAP);
    assert(mem.departed_opponents == 32u);
    assert(mem.active_opponents == KN_MM_OPPONENT_CAP - 32u);

    /* Insert 32 more players: should evict the 32 departed players first. */
    for (uint64_t i = 1u; i <= 32u; ++i) {
        uint64_t uid = 20000u + i;
        assert(kn_mm_on_player_join(&mem, uid, 5000u + i) != NULL);
        assert(kn_mm_find_opponent(&mem, uid) != NULL);
    }
    assert(mem.occupied_opponents == KN_MM_OPPONENT_CAP);
    assert(mem.departed_opponents == 0u);
    assert(mem.active_opponents == KN_MM_OPPONENT_CAP);

    /* Heavy churn beyond capacity for both opponents and obstacles. */
    for (uint64_t i = 1u; i <= 400u; ++i) {
        uint64_t uid = 30000u + i;
        assert(kn_mm_record_sighting(&mem, uid, (float)i, 0.0f, 0.0f,
                                     0.0f, 0.0f, 0.0f,
                                     (uint8_t)(i % KN_MM_NUM_ZONES),
                                     (uint8_t)(i % KN_MM_NUM_WEAPONS),
                                     0u, 10000u + i) == 0);
        assert(kn_mm_find_opponent(&mem, uid) != NULL);
    }
    assert(mem.occupied_opponents <= KN_MM_OPPONENT_CAP);

    for (uint32_t i = 1u; i <= 1200u; ++i) {
        uint64_t k = kn_mm_spatial_key((float)(i * 20u), 0.0f, (float)(i * 3u), i);
        assert(kn_mm_record_obstacle_event(&mem, k, KN_MM_OBS_STUCK,
                                           (float)(i * 20u), 0.0f, (float)(i * 3u),
                                           20000u + i) == 0);
        assert(kn_mm_find_obstacle(&mem, k) != NULL);
    }
    assert(mem.occupied_obstacles <= KN_MM_OBSTACLE_CAP);

    kn_mm_end_match(&mem);
}

static void run_benchmarks(void) {
    kn_match_memory_t mem;
    kn_mm_init(&mem, 1u);
    kn_mm_begin_match(&mem, 9001u, 1000u);

    /* Realistic match load: 32 opponents, 128 obstacles. */
    uint64_t uids[32];
    for (int i = 0; i < 32; ++i) {
        uids[i] = 0x100000ULL + (uint64_t)(i * 7919 + 17);
        assert(kn_mm_on_player_join(&mem, uids[i], 1000u) != NULL);
        assert(kn_mm_record_sighting(&mem, uids[i], (float)i, 0.0f, (float)i,
                                     1.0f, 0.0f, 1.0f, (uint8_t)(i & 15),
                                     (uint8_t)(i & 7), 0u, 1001u) == 0);
    }

    uint64_t okeys[128];
    for (int i = 0; i < 128; ++i) {
        okeys[i] = kn_mm_spatial_key((float)(i * 17), 0.0f, (float)(i * 23), (uint32_t)i);
        assert(kn_mm_record_obstacle_event(&mem, okeys[i], KN_MM_OBS_STUCK,
                                           (float)(i * 17), 0.0f, (float)(i * 23),
                                           1002u) == 0);
    }

    const uint64_t iters = 1000000ULL;
    volatile uint64_t sink = 0u;

    /* 1. Opponent O(1) lookup latency */
    uint64_t t0 = now_ns();
    for (uint64_t i = 0; i < iters; ++i) {
        const kn_mm_opponent_t *o = kn_mm_find_opponent(&mem, uids[i & 31u]);
        sink += o ? o->sightings : 0u;
    }
    uint64_t t1 = now_ns();
    double opp_lookup_ns = (double)(t1 - t0) / (double)iters;

    /* 2. Opponent sighting update latency */
    t0 = now_ns();
    for (uint64_t i = 0; i < iters; ++i) {
        int rc = kn_mm_record_sighting(&mem, uids[i & 31u],
                                       10.0f, 1.0f, -5.0f,
                                       0.5f, 0.0f, 0.2f,
                                       (uint8_t)(i & 15u), (uint8_t)(i & 7u), 1u,
                                       2000u + i);
        sink += (uint64_t)(rc == 0);
    }
    t1 = now_ns();
    double opp_update_ns = (double)(t1 - t0) / (double)iters;

    /* 3. Obstacle O(1) lookup latency */
    t0 = now_ns();
    for (uint64_t i = 0; i < iters; ++i) {
        const kn_mm_obstacle_t *obs = kn_mm_find_obstacle(&mem, okeys[i & 127u]);
        sink += obs ? obs->stuck_events : 0u;
    }
    t1 = now_ns();
    double obs_lookup_ns = (double)(t1 - t0) / (double)iters;

    /* 4. Obstacle event update latency */
    t0 = now_ns();
    for (uint64_t i = 0; i < iters; ++i) {
        int rc = kn_mm_record_obstacle_event(&mem, okeys[i & 127u],
                                             KN_MM_OBS_BLOCKED_SHOT,
                                             10.0f, 0.0f, 20.0f, 3000u + i);
        sink += (uint64_t)(rc == 0);
    }
    t1 = now_ns();
    double obs_update_ns = (double)(t1 - t0) / (double)iters;

    (void)sink;

    printf("sizeof(kn_match_memory_t) = %zu bytes (opponents=%u, obstacles=%u)\n",
           sizeof(kn_match_memory_t), KN_MM_OPPONENT_CAP, KN_MM_OBSTACLE_CAP);
    printf("bench opponent_lookup : %.2f ns/op (%llu ops)\n",
           opp_lookup_ns, (unsigned long long)iters);
    printf("bench opponent_update : %.2f ns/op (%llu ops)\n",
           opp_update_ns, (unsigned long long)iters);
    printf("bench obstacle_lookup : %.2f ns/op (%llu ops)\n",
           obs_lookup_ns, (unsigned long long)iters);
    printf("bench obstacle_update : %.2f ns/op (%llu ops)\n",
           obs_update_ns, (unsigned long long)iters);

    kn_mm_end_match(&mem);
}

int main(void) {
    test_opponent_learning_and_threats();
    test_leave_rejoin_lifecycle();
    test_match_purge_and_zero_carryover();
    test_obstacle_memory();
    test_bounded_ram_and_churn();
    run_benchmarks();
    printf("ALL kn_match_memory TESTS PASSED\n");
    return 0;
}
