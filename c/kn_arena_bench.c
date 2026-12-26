/*
 * kn_arena_bench.c - Real C11 Headless Truth Arena for KrunkBots vs KrunkNative bots.
 *
 * Links DIRECTLY against KrunkNative's real compiled shared library
 *   /home/dev/src/KrunkNative/cmake-build-release/libkn_shared.a
 * which contains the real, unmodified C11 implementations of:
 *   shared/src/bots.c
 *   shared/src/bot_move.c
 *   shared/src/bot_nav.c
 *   shared/src/bot_path.c
 *   shared/src/bot_squad.c
 *   shared/src/bot_objective.c
 *   shared/src/bot_sense.c
 *   shared/src/bot_policy.c
 *   + full KrunkNative physics, map geometry, hitboxes, raycasting, and weapons.
 *
 * ZERO mocks. ZERO hand-coded bot proxies. ZERO engine stubs required.
 *
 * Candidate KRBOT1 checkpoints are loaded and stepped read-only through
 * c/kn_policy.c (+ c/kn_map_los.c + crates/kr_bot_core/target/release/libkr_bot_core.a).
 *
 * Build command (from /home/dev/src/krunkbots/c):
 *   cc -std=c11 -O3 -Wall -Wextra -Werror \
 *     -I. -I../crates/kr_bot_core/include \
 *     -I/home/dev/src/KrunkNative/shared/include \
 *     -I/home/dev/src/KrunkNative/shared/lib/cJSON \
 *     -I/home/dev/src/KrunkNative/shared/lib/pcg_basic \
 *     -o kn_arena_bench \
 *     kn_arena_bench.c kn_policy.c kn_map_los.c \
 *     /home/dev/src/KrunkNative/cmake-build-release/libkn_shared.a \
 *     /home/dev/src/KrunkNative/cmake-build-release/shared/lib/cJSON/libcJSON.a \
 *     /home/dev/src/KrunkNative/cmake-build-release/shared/lib/pcg_basic/libpcg_basic.a \
 *     ../crates/kr_bot_core/target/release/libkr_bot_core.a \
 *     -lm -lpthread -ldl
 *
 * All KrunkNative symbols link cleanly with zero stubs and zero conflicts.
 */

#define _POSIX_C_SOURCE 200809L

/* Include KrunkNative real engine & bot headers first. */
#include <shared.h>
#include <bots.h>
#include <bot_policy.h>
#include <bot_sense.h>
#include <comp_lobby.h>
#include <game_config.h>
#include <ks_game.h>
#include <map_catalog.h>
#include <modes.h>
#include <pcg_basic.h>

/* Include KrunkBots policy seam (read-only). */
#include "kn_policy.h"

#include <math.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>

typedef struct {
    double dec_wr;
    double wr;
    double kd;
    double shots_per_match;
    double wr_train;
    double wr_heldout;
    double elapsed_ms;
    int self_kills;
    int self_deaths;
    int team_kills;
    int team_deaths;
    int trade_triggers;
    int callout_rotations;
    int crossfire_locks;
    int team_size;
    int matches;
    int vis_seen;
    int mute_fail;
} kn_arena_batch_result_t;

static pthread_mutex_t g_arena_mutex = PTHREAD_MUTEX_INITIALIZER;

#define ARENA_DEFAULT_MODEL "/var/tmp/krunk-data/aim_training/champion.krbot"
#define ARENA_DEFAULT_MAP_DIR "/home/dev/src/KrunkNative/assets/maps/official"
#define ARENA_CANDIDATE_UID 9001
#define ARENA_MAX_TEAM_SIZE 8
#define ARENA_HALF_PI 1.5707963267948966f

#ifndef KN_ARENA_LIB
/* ------------------------------------------------------------------ */
/* Pure C11 SHA-256 (avoids OpenSSL deprecation warnings / extra deps)  */
/* ------------------------------------------------------------------ */

typedef struct {
    uint32_t state[8];
    uint64_t bitlen;
    uint8_t data[64];
    size_t datalen;
} arena_sha256_t;

static const uint32_t k_sha256_k[64] = {
    0x428a2f98u, 0x71374491u, 0xb5c0fbcfu, 0xe9b5dba5u, 0x3956c25bu, 0x59f111f1u, 0x923f82a4u, 0xab1c5ed5u,
    0xd807aa98u, 0x12835b01u, 0x243185beu, 0x550c7dc3u, 0x72be5d74u, 0x80deb1feu, 0x9bdc06a7u, 0xc19bf174u,
    0xe49b69c1u, 0xefbe4786u, 0x0fc19dc6u, 0x240ca1ccu, 0x2de92c6fu, 0x4a7484aau, 0x5cb0a9dcu, 0x76f988dau,
    0x983e5152u, 0xa831c66du, 0xb00327c8u, 0xbf597fc7u, 0xc6e00bf3u, 0xd5a79147u, 0x06ca6351u, 0x14292967u,
    0x27b70a85u, 0x2e1b2138u, 0x4d2c6dfcu, 0x53380d13u, 0x650a7354u, 0x766a0abbu, 0x81c2c92eu, 0x92722c85u,
    0xa2bfe8a1u, 0xa81a664bu, 0xc24b8b70u, 0xc76c51a3u, 0xd192e819u, 0xd6990624u, 0xf40e3585u, 0x106aa070u,
    0x19a4c116u, 0x1e376c08u, 0x2748774cu, 0x34b0bcb5u, 0x391c0cb3u, 0x4ed8aa4au, 0x5b9cca4fu, 0x682e6ff3u,
    0x748f82eeu, 0x78a5636fu, 0x84c87814u, 0x8cc70208u, 0x90befffau, 0xa4506cebu, 0xbef9a3f7u, 0xc67178f2u
};

static inline uint32_t sha_rotr(uint32_t a, uint32_t b) {
    return (a >> b) | (a << (32u - b));
}

static void sha256_transform(arena_sha256_t *ctx, const uint8_t data[64]) {
    uint32_t m[64];
    for (int i = 0, j = 0; i < 16; ++i, j += 4) {
        m[i] = ((uint32_t)data[j] << 24) | ((uint32_t)data[j + 1] << 16) |
               ((uint32_t)data[j + 2] << 8) | ((uint32_t)data[j + 3]);
    }
    for (int i = 16; i < 64; ++i) {
        uint32_t s0 = sha_rotr(m[i - 15], 7) ^ sha_rotr(m[i - 15], 18) ^ (m[i - 15] >> 3);
        uint32_t s1 = sha_rotr(m[i - 2], 17) ^ sha_rotr(m[i - 2], 19) ^ (m[i - 2] >> 10);
        m[i] = m[i - 16] + s0 + m[i - 7] + s1;
    }
    uint32_t a = ctx->state[0], b = ctx->state[1], c = ctx->state[2], d = ctx->state[3];
    uint32_t e = ctx->state[4], f = ctx->state[5], g = ctx->state[6], h = ctx->state[7];
    for (int i = 0; i < 64; ++i) {
        uint32_t S1 = sha_rotr(e, 6) ^ sha_rotr(e, 11) ^ sha_rotr(e, 25);
        uint32_t ch = (e & f) ^ ((~e) & g);
        uint32_t t1 = h + S1 + ch + k_sha256_k[i] + m[i];
        uint32_t S0 = sha_rotr(a, 2) ^ sha_rotr(a, 13) ^ sha_rotr(a, 22);
        uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
        uint32_t t2 = S0 + maj;
        h = g; g = f; f = e; e = d + t1;
        d = c; c = b; b = a; a = t1 + t2;
    }
    ctx->state[0] += a; ctx->state[1] += b; ctx->state[2] += c; ctx->state[3] += d;
    ctx->state[4] += e; ctx->state[5] += f; ctx->state[6] += g; ctx->state[7] += h;
}

static void sha256_init(arena_sha256_t *ctx) {
    ctx->datalen = 0;
    ctx->bitlen = 0;
    ctx->state[0] = 0x6a09e667u; ctx->state[1] = 0xbb67ae85u;
    ctx->state[2] = 0x3c6ef372u; ctx->state[3] = 0xa54ff53au;
    ctx->state[4] = 0x510e527fu; ctx->state[5] = 0x9b05688cu;
    ctx->state[6] = 0x1f83d9abu; ctx->state[7] = 0x5be0cd19u;
}

static void sha256_update(arena_sha256_t *ctx, const uint8_t *data, size_t len) {
    for (size_t i = 0; i < len; ++i) {
        ctx->data[ctx->datalen++] = data[i];
        if (ctx->datalen == 64) {
            sha256_transform(ctx, ctx->data);
            ctx->bitlen += 512;
            ctx->datalen = 0;
        }
    }
}

static void sha256_final(arena_sha256_t *ctx, uint8_t hash[32]) {
    size_t i = ctx->datalen;
    if (ctx->datalen < 56) {
        ctx->data[i++] = 0x80;
        while (i < 56) ctx->data[i++] = 0;
    } else {
        ctx->data[i++] = 0x80;
        while (i < 64) ctx->data[i++] = 0;
        sha256_transform(ctx, ctx->data);
        memset(ctx->data, 0, 56);
    }
    ctx->bitlen += (uint64_t)ctx->datalen * 8u;
    for (int j = 0; j < 8; ++j) {
        ctx->data[63 - j] = (uint8_t)(ctx->bitlen >> (j * 8));
    }
    sha256_transform(ctx, ctx->data);
    for (int j = 0; j < 4; ++j) {
        for (int k = 0; k < 8; ++k) {
            hash[j + k * 4] = (uint8_t)((ctx->state[k] >> (24 - j * 8)) & 0xffu);
        }
    }
}

static int sha256_file_hex(const char *path, char out_hex[65]) {
    FILE *fp = fopen(path, "rb");
    if (!fp) return -1;
    arena_sha256_t ctx;
    sha256_init(&ctx);
    uint8_t buf[4096];
    size_t n;
    while ((n = fread(buf, 1, sizeof(buf), fp)) > 0) {
        sha256_update(&ctx, buf, n);
    }
    int err = ferror(fp);
    fclose(fp);
    if (err) return -1;
    uint8_t digest[32];
    sha256_final(&ctx, digest);
    static const char hex[] = "0123456789abcdef";
    for (int i = 0; i < 32; ++i) {
        out_hex[i * 2] = hex[(digest[i] >> 4) & 0xf];
        out_hex[i * 2 + 1] = hex[digest[i] & 0xf];
    }
    out_hex[64] = '\0';
    return 0;
}
#endif /* KN_ARENA_LIB */

/* ------------------------------------------------------------------ */
/* Timing & stats helpers                                             */
/* ------------------------------------------------------------------ */

static double now_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1000.0 + (double)ts.tv_nsec / 1e6;
}

typedef struct {
    int matches;
    int wins;
    int losses;
    int draws;
    int kills;
    int deaths;
    uint64_t shots;
    int trade_triggers;
    int callout_rotations;
    int crossfire_locks;
} split_stats_t;

static void stats_add_match(split_stats_t *s, int kills, int deaths, int best_opp_kills, uint64_t shots) {
    s->matches++;
    s->kills += kills;
    s->deaths += deaths;
    s->shots += shots;
    if (kills > best_opp_kills) {
        s->wins++;
    } else if (kills < best_opp_kills) {
        s->losses++;
    } else {
        s->draws++;
    }
}

static double stats_wr(const split_stats_t *s) {
    return (s->matches > 0) ? ((double)s->wins / (double)s->matches) : 0.0;
}

static double stats_dec_wr(const split_stats_t *s) {
    int dec = s->wins + s->losses;
    return (dec > 0) ? ((double)s->wins / (double)dec) : 0.0;
}

static double stats_kd(const split_stats_t *s) {
    if (s->deaths <= 0) return (double)s->kills;
    return (double)s->kills / (double)s->deaths;
}

/* ------------------------------------------------------------------ */
/* Map split definition (matches KrunkNative assets/maps/official/)   */
/* ------------------------------------------------------------------ */

typedef struct {
    int map_index;         /* official JSON prefix (<NN>_*.json) */
    const char *catalog_key;
    int is_heldout;        /* 0 = train, 1 = heldout */
} arena_map_t;

static const arena_map_t k_arena_maps[] = {
    { 0, "burg_new",     0 },
    { 1, "littletown",   0 },
    { 2, "sandstorm_v3", 0 },
    { 5, "shipment",     0 },
    { 3, "subzero_new",  1 },
    { 6, "freight",      1 },
};
static const int k_arena_map_count = (int)(sizeof(k_arena_maps) / sizeof(k_arena_maps[0]));

typedef struct {
    const char *name;
    const char *difficulty;
    const char *accuracy;
    const char *slide_hop;
} arena_tier_t;

static const arena_tier_t k_arena_tiers[] = {
    { "hard",   "1.8", "85",  "on" },
    { "expert", "3.0", "100", "on" },
};
static const int k_arena_tier_count = (int)(sizeof(k_arena_tiers) / sizeof(k_arena_tiers[0]));

/* ------------------------------------------------------------------ */
/* Per-match kill hook                                                */
/* ------------------------------------------------------------------ */

typedef struct {
    int victim_uid;
    int killer_uid;
} pending_death_t;

typedef struct {
    int self_uid;
    int team_size;
    int is_team_mode;
    int self_kills;
    int self_deaths;
    int team_a_kills;
    int team_a_deaths;
    int team_b_kills;
    float respawn_delay_s;
    float respawn_delays[ARENA_MAX_TEAM_SIZE];
    int opp_uids[32];
    int opp_kills[32];
    int opp_count;
    pending_death_t pending_deaths[32];
    int pending_death_count;
} match_telemetry_t;

static match_telemetry_t g_tel;

static int is_team_a_uid(int uid) {
    return uid >= ARENA_CANDIDATE_UID && uid < ARENA_CANDIDATE_UID + g_tel.team_size;
}

static void record_opp_kill(int uid) {
    for (int i = 0; i < g_tel.opp_count; ++i) {
        if (g_tel.opp_uids[i] == uid) {
            g_tel.opp_kills[i]++;
            return;
        }
    }
    if (g_tel.opp_count < 32) {
        g_tel.opp_uids[g_tel.opp_count] = uid;
        g_tel.opp_kills[g_tel.opp_count] = 1;
        g_tel.opp_count++;
    }
}

static void arena_send_hook(Game *game, int uid, int type, const void *payload, uint16_t length) {
    (void)game;
    (void)uid;
    (void)length;
    if (type != NET_PACKET_KILL || !payload) return;
    const NetKillPacket *kill = (const NetKillPacket *)payload;
    if (kill->killer_uid == kill->victim_uid) return;
    int killer_a = g_tel.is_team_mode ? is_team_a_uid(kill->killer_uid) : (kill->killer_uid == g_tel.self_uid);
    int victim_a = g_tel.is_team_mode ? is_team_a_uid(kill->victim_uid) : (kill->victim_uid == g_tel.self_uid);
    if (killer_a) {
        g_tel.team_a_kills++;
        if (kill->killer_uid == g_tel.self_uid) g_tel.self_kills++;
    } else if (kill->killer_uid > 0) {
        g_tel.team_b_kills++;
        record_opp_kill(kill->killer_uid);
    }
    if (victim_a) {
        float delay = (kill->respawn_delay > 0.0f) ? kill->respawn_delay : 1.0f;
        g_tel.team_a_deaths++;
        if (kill->victim_uid == g_tel.self_uid) {
            g_tel.self_deaths++;
            g_tel.respawn_delay_s = delay;
        }
        int idx = kill->victim_uid - ARENA_CANDIDATE_UID;
        if (idx >= 0 && idx < ARENA_MAX_TEAM_SIZE) {
            g_tel.respawn_delays[idx] = delay;
        }
    }
    if (g_tel.is_team_mode && (victim_a || killer_a) && g_tel.pending_death_count < 32) {
        g_tel.pending_deaths[g_tel.pending_death_count].victim_uid = kill->victim_uid;
        g_tel.pending_deaths[g_tel.pending_death_count].killer_uid = kill->killer_uid;
        g_tel.pending_death_count++;
    }
}

static void cleanup_game(Game *g) {
    if (!g) return;
    game_bots_remove_all(g);
    game_bots_free(g);
    for (size_t i = 0; i < g->player_count; ++i) {
        Player *p = g->players[i];
        if (!p) continue;
        free(p->loadout);
        free(p->ammo);
        free(p->reloads);
        free(p->input_queue);
        free(p);
    }
    free(g->players);
    g->players = NULL;
    g->player_count = 0;
    game_config_free(g);
    comp_lobby_free(g);
    ks_game_free(g);
    if (g->map) {
        map_fini(g->map);
        free(g->map);
        g->map = NULL;
    }
    /* g->maps and g->modes are caller stack arrays passed to game_configure(). */
    g->maps = NULL;
    g->map_count = 0;
    g->modes = NULL;
    g->mode_count = 0;
    free(g->map_catalog_ids);
    g->map_catalog_ids = NULL;
    free(g->weapons);
    g->weapons = NULL;
    g->weapon_count = 0;
    free(g->classes);
    g->classes = NULL;
    g->class_count = 0;
    free(g->vote_kick);
    g->vote_kick = NULL;
}

static void ensure_map_cwd(const char *map_dir) {
    if (map_dir && map_dir[0]) {
        setenv("KN_MAP_DIR", map_dir, 1);
    } else if (!getenv("KN_MAP_DIR")) {
        setenv("KN_MAP_DIR", ARENA_DEFAULT_MAP_DIR, 1);
    }
    if (access("./assets/maps/official/00_burg.json", R_OK) == 0) return;

    const char *env_dir = getenv("KN_MAP_DIR");
    if (env_dir && env_dir[0]) {
        const char *suffix = "/assets/maps/official";
        size_t slen = strlen(suffix);
        size_t elen = strlen(env_dir);
        while (elen > 1 && env_dir[elen - 1] == '/') elen--;
        if (elen > slen && strncmp(env_dir + elen - slen, suffix, slen) == 0) {
            char root[1024];
            size_t rlen = elen - slen;
            if (rlen < sizeof(root)) {
                memcpy(root, env_dir, rlen);
                root[rlen] = '\0';
                if (chdir(root) == 0 && access("./assets/maps/official/00_burg.json", R_OK) == 0) {
                    return;
                }
            }
        }
    }
    if (chdir("/home/dev/src/KrunkNative") == 0) {
        (void)access("./assets/maps/official/00_burg.json", R_OK);
    }
}

static Player *spawn_candidate(Game *game, int uid, int class_index, int team) {
    Player *p = player_init(game);
    p->uid = uid;
    p->team = team;
    p->class_index = class_index;
    if (team > 0) {
        snprintf(p->name, sizeof(p->name), "KrunkBot_%d", uid - ARENA_CANDIDATE_UID + 1);
    } else {
        snprintf(p->name, sizeof(p->name), "KrunkBot");
    }
    game_players_add(game, p);
    player_spawn(p);
    return p;
}

static unsigned int player_shot_serial(const Player *p) {
    if (!p) return 0u;
    return (unsigned int)p->life_shots + p->shot_count;
}

static void feed_policy_peers(kn_policy_ctx_t *ctx, const Game *game, const Player *self) {
    kn_policy_ctx_reset_peers(ctx);
    kn_policy_ctx_set_self_sid(ctx, self->uid);

    for (size_t i = 0; i < game->player_count; ++i) {
        const Player *p = game->players[i];
        if (!p) continue;
        kn_policy_peer_t peer;
        memset(&peer, 0, sizeof(peer));
        peer.sid = p->uid;
        snprintf(peer.socket_id, sizeof(peer.socket_id), "%d", p->uid);
        peer.x = (double)p->position.x;
        peer.y = (double)p->position.y;
        peer.z = (double)p->position.z;
        peer.vx = (double)p->velocity.x * 1000.0;
        peer.vy = (double)p->velocity.y * 1000.0;
        peer.vz = (double)p->velocity.z * 1000.0;
        peer.yaw = (double)p->direction.y;
        peer.pitch = (double)p->direction.x;
        peer.hp = (double)p->health;
        peer.max_hp = (double)(p->max_health > 0 ? p->max_health : 100);
        peer.weapon = p->loadout_index;
        peer.on_ground = p->on_ground ? 1 : 0;
        peer.crouching = (p->crouch_val > 0.3f) ? 1 : 0;
        peer.alive = (p->active && p->health > 0.0f) ? 1 : 0;
        peer.is_self = (p->uid == self->uid) ? 1 : 0;
        peer.seen = 1;
        peer.team = p->team;
        kn_policy_ctx_update_peer(ctx, &peer);
    }
}

static int lock_pair_present(const int32_t owners[KN_SQUAD_MAX_LOCKS],
                             const int32_t targets[KN_SQUAD_MAX_LOCKS],
                             int count,
                             int32_t owner_sid,
                             int32_t target_sid) {
    for (int i = 0; i < count; ++i) {
        if (owners[i] == owner_sid && targets[i] == target_sid) return 1;
    }
    return 0;
}

static int run_match(kn_policy_ctx_t **ctxs,
                     int team_size,
                     const arena_map_t *amap,
                     const arena_tier_t *tier,
                     int opponents,
                     int seed,
                     float duration_s,
                     float hz,
                     int *out_kills,
                     int *out_deaths,
                     int *out_best_opp,
                     uint64_t *out_shots,
                     int *out_vis_seen,
                     int *out_trade_triggers,
                     int *out_callout_rotations,
                     int *out_crossfire_locks) {
    int is_team_mode = (team_size > 1);
    int cat_idx = map_catalog_index_of_key(amap->catalog_key);
    const cJSON *mjson = (cat_idx >= 0) ? map_catalog_json((size_t)cat_idx) : NULL;
    if (!mjson) {
        fprintf(stderr, "kn_arena_bench: map catalog missing '%s'\n", amap->catalog_key);
        return -1;
    }

    kn_squad_blackboard_t squad_bb;
    if (is_team_mode) {
        kn_squad_board_reset(&squad_bb, 1);
    }

    for (int i = 0; i < team_size; ++i) {
        if (kn_policy_ctx_set_map_index(ctxs[i], amap->map_index) != 0) {
            fprintf(stderr, "kn_arena_bench: warning: kn_policy failed to load map index %d\n", amap->map_index);
        }
        kn_policy_ctx_set_squad_board(ctxs[i], is_team_mode ? &squad_bb : NULL);
    }

    const cJSON *maps[1] = { mjson };
    int modes[1] = { is_team_mode ? MODE_ID_TDM : MODE_ID_FFA };
    Game g;
    memset(&g, 0, sizeof(g));
    game_configure(&g, NULL, maps, 1, modes, 1, NULL, 0, NULL, 0);
    g.hooks.send = arena_send_hook;
    g.config.max_players = is_team_mode ? (team_size * 2 + 2) : (opponents + 2);
    g.round_length = duration_s + 60.0f;
    game_init(&g, 0, 0, 1);
    if (!g.ready) {
        fprintf(stderr, "kn_arena_bench: game_init failed for '%s'\n", amap->catalog_key);
        for (int i = 0; i < team_size; ++i) kn_policy_ctx_set_squad_board(ctxs[i], NULL);
        cleanup_game(&g);
        return -1;
    }

    pcg32_srandom((uint64_t)(10007u * (unsigned)(amap->map_index + 1) +
                             7919u * (unsigned)(seed + 1) +
                             (unsigned)(tier->name[0] * 31u)),
                  54u);

    /* Configure real KrunkNative bots (no diversity randomizer, exact tier). */
    game_bots_set_diversity(&g, 0, seed + 1);
    char arg_diff[32], arg_acc[32], arg_hop[32];
    snprintf(arg_diff, sizeof(arg_diff), "difficulty=%s", tier->difficulty);
    snprintf(arg_acc, sizeof(arg_acc), "accuracy=%s", tier->accuracy);
    snprintf(arg_hop, sizeof(arg_hop), "slideHop=%s", tier->slide_hop);
    char *argv_bot[] = {
        arg_diff,
        arg_acc,
        arg_hop,
        "attackTarget=on",
        "targetDistance=1400",
        "targetBots=on",
        is_team_mode ? "targetTeam=off" : "targetTeam=on",
        "canRespawn=on",
    };
    BotAssignments assign;
    bot_parse_assignments((int)(sizeof(argv_bot) / sizeof(argv_bot[0])), argv_bot, &assign);
    game_bots_configure(&g, &assign);

    if (is_team_mode) {
        game_bots_set_quota(&g, 0, 0);
        char *argv_b[] = {
            arg_diff,
            arg_acc,
            arg_hop,
            "attackTarget=on",
            "targetDistance=1400",
            "targetBots=on",
            "targetTeam=off",
            "canRespawn=on",
            "team=2",
        };
        BotAssignments assign_b;
        bot_parse_assignments((int)(sizeof(argv_b) / sizeof(argv_b[0])), argv_b, &assign_b);
        for (int bi = 0; bi < team_size; ++bi) {
            GameBot *gb = game_bots_add(&g, &assign_b, NULL, 0.0f);
            if (gb && gb->player) {
                gb->team = 2;
                gb->player->team = 2;
            }
        }
    } else {
        game_bots_set_quota(&g, opponents, 0);
    }

    Player *candidates[ARENA_MAX_TEAM_SIZE];
    memset(candidates, 0, sizeof(candidates));
    for (int i = 0; i < team_size; ++i) {
        candidates[i] = spawn_candidate(&g, ARENA_CANDIDATE_UID + i, 0, is_team_mode ? 1 : 0);
        if (!candidates[i]) {
            for (int j = 0; j < team_size; ++j) kn_policy_ctx_set_squad_board(ctxs[j], NULL);
            cleanup_game(&g);
            return -1;
        }
    }

    memset(&g_tel, 0, sizeof(g_tel));
    g_tel.self_uid = ARENA_CANDIDATE_UID;
    g_tel.team_size = team_size;
    g_tel.is_team_mode = is_team_mode;

    const float dt_s = 1.0f / hz;
    const double dt_ms = (double)dt_s * 1000.0;
    const int steps = (int)lroundf(duration_s * hz);
    double sim_now = 0.0;
    int input_seq = 0;
    uint64_t total_shots = 0;
    unsigned int prev_serial[ARENA_MAX_TEAM_SIZE];
    int prev_alive[ARENA_MAX_TEAM_SIZE];
    float dead_elapsed_s[ARENA_MAX_TEAM_SIZE];
    kn_squad_behaviour_t prev_beh[ARENA_MAX_TEAM_SIZE];
    int32_t prev_lock_owners[KN_SQUAD_MAX_LOCKS];
    int32_t prev_lock_targets[KN_SQUAD_MAX_LOCKS];
    int prev_lock_count = 0;

    for (int i = 0; i < team_size; ++i) {
        prev_serial[i] = player_shot_serial(candidates[i]);
        prev_alive[i] = (candidates[i]->active && candidates[i]->health > 0.0f) ? 1 : 0;
        dead_elapsed_s[i] = 0.0f;
        prev_beh[i] = KN_BEH_NONE;
    }

    const int debug = (getenv("ARENA_DEBUG") != NULL);
    int policy_shoot_ticks = 0;
    int vis_seen = 0;
    int trade_triggers = 0;
    int callout_rotations = 0;
    int crossfire_locks = 0;

    for (int step = 0; step < steps; ++step) {
        sim_now += (double)dt_s;

        if (is_team_mode) {
            kn_squad_board_tick(&squad_bb, (double)dt_s);
        }

        for (int i = 0; i < team_size; ++i) {
            Player *self = candidates[i];
            kn_policy_ctx_t *ctx = ctxs[i];
            int alive = (self->active && self->health > 0.0f) ? 1 : 0;
            if (alive && !prev_alive[i]) {
                prev_serial[i] = player_shot_serial(self);
                dead_elapsed_s[i] = 0.0f;
            }
            prev_alive[i] = alive;

            if (alive) {
                if (!vis_seen) {
                    for (size_t pi = 0; pi < g.player_count; ++pi) {
                        const Player *op = g.players[pi];
                        int is_enemy = is_team_mode ? (op && op->team != self->team) : (op && op->uid != self->uid);
                        if (is_enemy && op->active && op->health > 0.0f &&
                            bot_sense_los(&g, self, op) >= 0) {
                            vis_seen = 1;
                            break;
                        }
                    }
                }
                feed_policy_peers(ctx, &g, self);
                double pitch_milli = 0.0, yaw_milli = 0.0;
                int move_dir = -1, shoot = 0, reload = 0;
                if (kn_policy_ctx_input(ctx, dt_ms, &pitch_milli, &yaw_milli, &move_dir, &shoot, &reload) == 0) {
                    if (shoot) policy_shoot_ticks++;
                    Input in;
                    memset(&in, 0, sizeof(in));
                    in.seq = ++input_seq;
                    in.move_dir = move_dir;
                    in.delta = dt_s;
                    float pitch = (float)(pitch_milli / 1000.0);
                    float yaw = (float)(yaw_milli / 1000.0);
                    if (pitch > ARENA_HALF_PI) pitch = ARENA_HALF_PI;
                    if (pitch < -ARENA_HALF_PI) pitch = -ARENA_HALF_PI;
                    in.x_dir = pitch;
                    in.y_dir = player_wrap_yaw(yaw);
                    in.jump = (unsigned char)(kn_policy_ctx_last_jump(ctx) ? 1 : 0);
                    in.crouch = (unsigned char)(kn_policy_ctx_last_crouch(ctx) ? 1 : 0);
                    in.scope = (unsigned char)(kn_policy_ctx_last_ads(ctx) ? 1 : 0);
                    in.shoot = (unsigned char)(shoot ? 1 : 0);
                    in.reload = (unsigned char)(reload ? 1 : 0);
                    player_queue_input(self, &in);

                    if (is_team_mode) {
                        kn_squad_decision_t dec;
                        if (kn_policy_ctx_last_squad_decision(ctx, &dec) == 0) {
                            if (dec.behaviour == KN_BEH_TRADE_ON_CONTACT &&
                                prev_beh[i] != KN_BEH_TRADE_ON_CONTACT) {
                                trade_triggers++;
                            }
                            if (dec.behaviour == KN_BEH_ROTATE_ON_CALLOUT &&
                                prev_beh[i] != KN_BEH_ROTATE_ON_CALLOUT) {
                                callout_rotations++;
                            }
                            prev_beh[i] = dec.behaviour;
                        }
                    }
                }
            }
        }

        if (is_team_mode) {
            int32_t cur_owners[KN_SQUAD_MAX_LOCKS];
            int32_t cur_targets[KN_SQUAD_MAX_LOCKS];
            int cur_count = 0;
            for (int li = 0; li < KN_SQUAD_MAX_LOCKS; ++li) {
                if (squad_bb.locks[li].owner_sid >= 0 && squad_bb.locks[li].ttl_s > 0.0) {
                    int32_t o = squad_bb.locks[li].owner_sid;
                    int32_t t = squad_bb.locks[li].target_sid;
                    if (!lock_pair_present(prev_lock_owners, prev_lock_targets, prev_lock_count, o, t)) {
                        crossfire_locks++;
                    }
                    if (cur_count < KN_SQUAD_MAX_LOCKS) {
                        cur_owners[cur_count] = o;
                        cur_targets[cur_count] = t;
                        cur_count++;
                    }
                }
            }
            for (int li = 0; li < cur_count; ++li) {
                prev_lock_owners[li] = cur_owners[li];
                prev_lock_targets[li] = cur_targets[li];
            }
            prev_lock_count = cur_count;
        }

        g_tel.pending_death_count = 0;
        game_tick(&g, (float)sim_now, dt_s);

        if (is_team_mode && g_tel.pending_death_count > 0) {
            for (int di = 0; di < g_tel.pending_death_count; ++di) {
                int vuid = g_tel.pending_deaths[di].victim_uid;
                int kuid = g_tel.pending_deaths[di].killer_uid;
                int same_team = is_team_a_uid(vuid) ? 1 : 0;
                double kpos[3] = { 0.0, 0.0, 0.0 };
                const double *kpos_ptr = NULL;
                for (size_t pi = 0; pi < g.player_count; ++pi) {
                    const Player *pl = g.players[pi];
                    if (pl && pl->uid == kuid) {
                        kpos[0] = (double)pl->position.x;
                        kpos[1] = (double)pl->position.y;
                        kpos[2] = (double)pl->position.z;
                        kpos_ptr = kpos;
                        break;
                    }
                }
                kn_squad_board_on_death(&squad_bb, vuid, kuid, kpos_ptr, same_team);
            }
            g_tel.pending_death_count = 0;
        }

        for (int i = 0; i < team_size; ++i) {
            Player *self = candidates[i];
            unsigned int cur_serial = player_shot_serial(self);
            if (cur_serial >= prev_serial[i]) {
                total_shots += (uint64_t)(cur_serial - prev_serial[i]);
            }
            prev_serial[i] = cur_serial;

            /* Ensure candidate respawns cleanly after server death delay. */
            if (!self->active || self->health <= 0.0f) {
                dead_elapsed_s[i] += dt_s;
                float delay_s = (g_tel.respawn_delays[i] > 0.0f) ? g_tel.respawn_delays[i] : 1.0f;
                if (dead_elapsed_s[i] >= delay_s) {
                    player_spawn(self);
                    dead_elapsed_s[i] = 0.0f;
                    prev_serial[i] = player_shot_serial(self);
                    prev_alive[i] = 1;
                }
            }
        }
    }

    int best_opp = 0;
    if (is_team_mode) {
        best_opp = g_tel.team_b_kills;
    } else {
        for (int i = 0; i < g_tel.opp_count; ++i) {
            if (g_tel.opp_kills[i] > best_opp) best_opp = g_tel.opp_kills[i];
        }
    }

    if (debug) {
        Player *p0 = candidates[0];
        fprintf(stderr,
                "[arena] map=%s tier=%s team_size=%d seed=%d k=%d d=%d best_opp=%d shots=%llu shoot_ticks=%d "
                "trades=%d rotations=%d locks=%d self_pos=(%.1f,%.1f,%.1f) hspd=%.1f\n",
                amap->catalog_key, tier->name, team_size, seed,
                g_tel.team_a_kills, g_tel.team_a_deaths, best_opp,
                (unsigned long long)total_shots, policy_shoot_ticks,
                trade_triggers, callout_rotations, crossfire_locks,
                p0->position.x, p0->position.y, p0->position.z,
                hypotf(p0->velocity.x, p0->velocity.z) * 1000.0f);
    }

    *out_kills = g_tel.team_a_kills;
    *out_deaths = g_tel.team_a_deaths;
    *out_best_opp = best_opp;
    *out_shots = total_shots;
    if (out_vis_seen) *out_vis_seen = vis_seen;
    if (out_trade_triggers) *out_trade_triggers = trade_triggers;
    if (out_callout_rotations) *out_callout_rotations = callout_rotations;
    if (out_crossfire_locks) *out_crossfire_locks = crossfire_locks;

    for (int i = 0; i < team_size; ++i) {
        kn_policy_ctx_set_squad_board(ctxs[i], NULL);
    }
    cleanup_game(&g);
    return 0;
}

static int arena_eval_internal(const char *model_path,
                               int seeds,
                               float duration_s,
                               float hz,
                               int opponents,
                               int team_size,
                               int run_hard,
                               int run_expert,
                               int run_train,
                               int run_heldout,
                               const char *map_dir,
                               split_stats_t *out_total,
                               split_stats_t *out_train,
                               split_stats_t *out_heldout,
                               split_stats_t out_tier[2],
                               int *out_vis_seen,
                               int *out_mute_fail,
                               double *out_elapsed_ms) {
    if (!model_path || !model_path[0]) return -1;
    if (seeds < 1) seeds = 1;
    if (team_size < 1) team_size = 1;
    if (team_size > ARENA_MAX_TEAM_SIZE) team_size = ARENA_MAX_TEAM_SIZE;
    if (team_size > 1) opponents = team_size;
    if (opponents < 1) opponents = 1;
    if (opponents > 8) opponents = 8;
    if (duration_s < 5.0f) duration_s = 5.0f;
    if (hz < 15.0f) hz = 15.0f;

    ensure_map_cwd(map_dir);

    double t0 = now_ms();

    /* Guarantee KrunkNative Hard/Expert opponents never use global g_bot_policy (no mirror match). */
    bot_policy_clear(&g_bot_policy);
    if (bot_policy_is_enabled() != 0) {
        fprintf(stderr, "kn_arena_bench: FATAL: global g_bot_policy is enabled (mirror-clone guard)\n");
        return -1;
    }

    kn_policy_ctx_t *ctxs[ARENA_MAX_TEAM_SIZE];
    memset(ctxs, 0, sizeof(ctxs));
    for (int i = 0; i < team_size; ++i) {
        ctxs[i] = kn_policy_ctx_create();
        if (!ctxs[i] || kn_policy_ctx_init(ctxs[i], model_path) != 0) {
            fprintf(stderr, "kn_arena_bench: kn_policy_ctx_init failed for '%s'\n", model_path);
            for (int j = 0; j < team_size; ++j) {
                if (ctxs[j]) kn_policy_ctx_destroy(ctxs[j]);
            }
            return -1;
        }
    }

    split_stats_t total_stats = {0};
    split_stats_t train_stats = {0};
    split_stats_t heldout_stats = {0};
    split_stats_t tier_stats[2] = {{0}, {0}};
    int any_vis_seen = 0;

    for (int m = 0; m < k_arena_map_count; ++m) {
        const arena_map_t *amap = &k_arena_maps[m];
        if (amap->is_heldout && !run_heldout) continue;
        if (!amap->is_heldout && !run_train) continue;

        for (int ti = 0; ti < k_arena_tier_count; ++ti) {
            if (ti == 0 && !run_hard) continue;
            if (ti == 1 && !run_expert) continue;

            for (int sd = 0; sd < seeds; ++sd) {
                int kills = 0, deaths = 0, best_opp = 0, vis_seen = 0;
                int trades = 0, rotations = 0, locks = 0;
                uint64_t shots = 0;
                if (run_match(ctxs, team_size, amap, &k_arena_tiers[ti], opponents, sd,
                              duration_s, hz, &kills, &deaths, &best_opp, &shots, &vis_seen,
                              &trades, &rotations, &locks) != 0) {
                    fprintf(stderr, "kn_arena_bench: match failed map=%s tier=%s seed=%d\n",
                            amap->catalog_key, k_arena_tiers[ti].name, sd);
                    for (int j = 0; j < team_size; ++j) kn_policy_ctx_destroy(ctxs[j]);
                    return -1;
                }
                if (vis_seen) any_vis_seen = 1;
                stats_add_match(&total_stats, kills, deaths, best_opp, shots);
                total_stats.trade_triggers += trades;
                total_stats.callout_rotations += rotations;
                total_stats.crossfire_locks += locks;
                if (amap->is_heldout) {
                    stats_add_match(&heldout_stats, kills, deaths, best_opp, shots);
                    heldout_stats.trade_triggers += trades;
                    heldout_stats.callout_rotations += rotations;
                    heldout_stats.crossfire_locks += locks;
                } else {
                    stats_add_match(&train_stats, kills, deaths, best_opp, shots);
                    train_stats.trade_triggers += trades;
                    train_stats.callout_rotations += rotations;
                    train_stats.crossfire_locks += locks;
                }
                stats_add_match(&tier_stats[ti], kills, deaths, best_opp, shots);
                tier_stats[ti].trade_triggers += trades;
                tier_stats[ti].callout_rotations += rotations;
                tier_stats[ti].crossfire_locks += locks;
            }
        }
    }

    for (int j = 0; j < team_size; ++j) kn_policy_ctx_destroy(ctxs[j]);

    double elapsed_ms = now_ms() - t0;
    double shots_per_match = (total_stats.matches > 0)
                                 ? ((double)total_stats.shots / (double)total_stats.matches)
                                 : 0.0;
    int mute_fail = ((opponents >= 4 || team_size >= 4) && any_vis_seen && shots_per_match == 0.0);

    if (out_total) *out_total = total_stats;
    if (out_train) *out_train = train_stats;
    if (out_heldout) *out_heldout = heldout_stats;
    if (out_tier) { out_tier[0] = tier_stats[0]; out_tier[1] = tier_stats[1]; }
    if (out_vis_seen) *out_vis_seen = any_vis_seen;
    if (out_mute_fail) *out_mute_fail = mute_fail;
    if (out_elapsed_ms) *out_elapsed_ms = elapsed_ms;
    return 0;
}

/* Zero-subprocess C11 library entry point (thread-safe via g_arena_mutex).
 * Returns 0 on success, 3 if the 1v4/4v4 vis=1 mute sanity gate tripped, or -1 on error. */
int kn_arena_eval_batch(const char *model_path,
                        int seeds,
                        float duration_s,
                        float hz,
                        int opponents,
                        int run_hard,
                        int run_expert,
                        int run_train,
                        int run_heldout,
                        const char *map_dir,
                        kn_arena_batch_result_t *out) {
    if (!model_path || !out) return -1;
    memset(out, 0, sizeof(*out));
    split_stats_t total_stats = {0}, train_stats = {0}, heldout_stats = {0}, tier_stats[2] = {{0}, {0}};
    int vis_seen = 0, mute_fail = 0;
    double elapsed_ms = 0.0;

    pthread_mutex_lock(&g_arena_mutex);
    int rc = arena_eval_internal(model_path, seeds, duration_s, hz, opponents, 1,
                                 run_hard, run_expert, run_train, run_heldout, map_dir,
                                 &total_stats, &train_stats, &heldout_stats, tier_stats,
                                 &vis_seen, &mute_fail, &elapsed_ms);
    pthread_mutex_unlock(&g_arena_mutex);
    if (rc != 0) return -1;

    out->dec_wr = stats_dec_wr(&total_stats);
    out->wr = stats_wr(&total_stats);
    out->kd = stats_kd(&total_stats);
    out->shots_per_match = (total_stats.matches > 0)
                               ? ((double)total_stats.shots / (double)total_stats.matches)
                               : 0.0;
    out->wr_train = stats_wr(&train_stats);
    out->wr_heldout = stats_wr(&heldout_stats);
    out->elapsed_ms = elapsed_ms;
    out->self_kills = total_stats.kills;
    out->self_deaths = total_stats.deaths;
    out->team_kills = total_stats.kills;
    out->team_deaths = total_stats.deaths;
    out->trade_triggers = total_stats.trade_triggers;
    out->callout_rotations = total_stats.callout_rotations;
    out->crossfire_locks = total_stats.crossfire_locks;
    out->team_size = 1;
    out->matches = total_stats.matches;
    out->vis_seen = vis_seen;
    out->mute_fail = mute_fail;
    return mute_fail ? 3 : 0;
}

#ifndef KN_ARENA_LIB

static void print_split_json(const char *name, const split_stats_t *s, int trailing_comma) {
    printf("    \"%s\": {\"matches\": %d, \"wins\": %d, \"losses\": %d, \"draws\": %d, "
           "\"wr\": %.4f, \"dec_wr\": %.4f, \"kd\": %.4f, \"kills\": %d, \"deaths\": %d}%s\n",
           name, s->matches, s->wins, s->losses, s->draws,
           stats_wr(s), stats_dec_wr(s), stats_kd(s), s->kills, s->deaths,
           trailing_comma ? "," : "");
}

static void usage(const char *prog) {
    fprintf(stderr,
            "Usage: %s [--model|--weights <path>] [--seeds <n>] [--duration <sec>] [--hz <hz>]\n"
            "          [--opponents <n>] [--team-size <n>] [--tiers hard|expert|both]\n"
            "          [--split all|train|heldout] [--map-dir <dir>] [--serve]\n",
            prog);
}

/* Accept either a positive integer count ("3") or a comma-separated list ("101,202,303"). */
static int parse_seeds_arg(const char *arg) {
    if (!arg || !arg[0]) return 1;
    if (strchr(arg, ',')) {
        int count = 0;
        const char *p = arg;
        while (*p) {
            while (*p == ' ' || *p == '\t' || *p == ',') p++;
            if (!*p) break;
            count++;
            while (*p && *p != ',') p++;
        }
        return (count > 0) ? count : 1;
    }
    int n = atoi(arg);
    return (n > 0) ? n : 1;
}

static int run_serve_loop(void) {
    char line[4096];
    while (fgets(line, sizeof(line), stdin)) {
        size_t len = strlen(line);
        while (len > 0 && (line[len - 1] == '\n' || line[len - 1] == '\r')) line[--len] = '\0';
        if (len == 0) continue;
        if (strcmp(line, "QUIT") == 0) break;

        char *toks[10];
        int ntok = 0;
        char *p = line;
        while (ntok < 10) {
            toks[ntok++] = p;
            char *tab = strchr(p, '\t');
            if (!tab) break;
            *tab = '\0';
            p = tab + 1;
        }
        if (ntok < 9) {
            printf("-1 0 0 0 0 0 0 0 0 0 0 0 0\n");
            fflush(stdout);
            continue;
        }
        const char *model_path = toks[0];
        int seeds = parse_seeds_arg(toks[1]);
        float duration_s = (float)atof(toks[2]);
        float hz = (float)atof(toks[3]);
        int opponents = atoi(toks[4]);
        int run_hard = atoi(toks[5]);
        int run_expert = atoi(toks[6]);
        int run_train = atoi(toks[7]);
        int run_heldout = atoi(toks[8]);
        const char *map_dir = (ntok >= 10 && toks[9][0]) ? toks[9] : NULL;

        kn_arena_batch_result_t r;
        int rc = kn_arena_eval_batch(model_path, seeds, duration_s, hz, opponents,
                                     run_hard, run_expert, run_train, run_heldout, map_dir, &r);
        printf("%d %.6f %.6f %.6f %.4f %.6f %.6f %d %d %d %d %d %.2f\n",
               rc, r.wr, r.dec_wr, r.kd, r.shots_per_match,
               r.wr_train, r.wr_heldout,
               r.self_kills, r.self_deaths, r.matches, r.vis_seen, r.mute_fail, r.elapsed_ms);
        fflush(stdout);
    }
    return 0;
}

int main(int argc, char **argv) {
    const char *model_path = ARENA_DEFAULT_MODEL;
    const char *map_dir = NULL;
    int seeds = 1;
    int opponents = 1;
    int team_size = 1;
    float duration_s = 45.0f;
    float hz = 30.0f;
    int run_hard = 1, run_expert = 1;
    int run_train = 1, run_heldout = 1;

    for (int i = 1; i < argc; ++i) {
        if ((strcmp(argv[i], "--model") == 0 || strcmp(argv[i], "--weights") == 0) && i + 1 < argc) {
            model_path = argv[++i];
        } else if (strcmp(argv[i], "--seeds") == 0 && i + 1 < argc) {
            seeds = parse_seeds_arg(argv[++i]);
        } else if (strcmp(argv[i], "--duration") == 0 && i + 1 < argc) {
            duration_s = (float)atof(argv[++i]);
        } else if (strcmp(argv[i], "--hz") == 0 && i + 1 < argc) {
            hz = (float)atof(argv[++i]);
        } else if (strcmp(argv[i], "--opponents") == 0 && i + 1 < argc) {
            opponents = atoi(argv[++i]);
        } else if (strcmp(argv[i], "--team-size") == 0 && i + 1 < argc) {
            team_size = atoi(argv[++i]);
        } else if (strcmp(argv[i], "--map-dir") == 0 && i + 1 < argc) {
            map_dir = argv[++i];
        } else if (strcmp(argv[i], "--tiers") == 0 && i + 1 < argc) {
            const char *t = argv[++i];
            if (strcmp(t, "hard") == 0) { run_hard = 1; run_expert = 0; }
            else if (strcmp(t, "expert") == 0) { run_hard = 0; run_expert = 1; }
            else if (strcmp(t, "both") == 0) { run_hard = 1; run_expert = 1; }
            else { usage(argv[0]); return 2; }
        } else if (strcmp(argv[i], "--split") == 0 && i + 1 < argc) {
            const char *sp = argv[++i];
            if (strcmp(sp, "train") == 0) { run_train = 1; run_heldout = 0; }
            else if (strcmp(sp, "heldout") == 0) { run_train = 0; run_heldout = 1; }
            else if (strcmp(sp, "all") == 0) { run_train = 1; run_heldout = 1; }
            else { usage(argv[0]); return 2; }
        } else if (strcmp(argv[i], "--serve") == 0) {
            return run_serve_loop();
        } else if (strcmp(argv[i], "--help") == 0 || strcmp(argv[i], "-h") == 0) {
            usage(argv[0]);
            return 0;
        } else if (argv[i][0] != '-') {
            model_path = argv[i];
        } else {
            fprintf(stderr, "kn_arena_bench: unknown option '%s'\n", argv[i]);
            usage(argv[0]);
            return 2;
        }
    }

    if (seeds < 1) seeds = 1;
    if (team_size < 1) team_size = 1;
    if (team_size > ARENA_MAX_TEAM_SIZE) team_size = ARENA_MAX_TEAM_SIZE;
    if (team_size > 1) opponents = team_size;
    if (opponents < 1) opponents = 1;
    if (opponents > 8) opponents = 8;
    if (duration_s < 5.0f) duration_s = 5.0f;
    if (hz < 15.0f) hz = 15.0f;

    ensure_map_cwd(map_dir);

    char sha256[65];
    if (sha256_file_hex(model_path, sha256) != 0) {
        fprintf(stderr, "kn_arena_bench: failed to read/hash model '%s'\n", model_path);
        return 1;
    }

    split_stats_t total_stats = {0};
    split_stats_t train_stats = {0};
    split_stats_t heldout_stats = {0};
    split_stats_t tier_stats[2] = {{0}, {0}};
    int any_vis_seen = 0;
    int mute_fail = 0;
    double elapsed_ms = 0.0;

    if (arena_eval_internal(model_path, seeds, duration_s, hz, opponents, team_size,
                            run_hard, run_expert, run_train, run_heldout, map_dir,
                            &total_stats, &train_stats, &heldout_stats, tier_stats,
                            &any_vis_seen, &mute_fail, &elapsed_ms) != 0) {
        return 1;
    }

    double shots_per_match = (total_stats.matches > 0)
                                 ? ((double)total_stats.shots / (double)total_stats.matches)
                                 : 0.0;

    printf("{\n");
    printf("  \"model_path\": \"%s\",\n", model_path);
    printf("  \"sha256\": \"%s\",\n", sha256);
    printf("  \"dec_wr\": %.4f,\n", stats_dec_wr(&total_stats));
    printf("  \"wr\": %.4f,\n", stats_wr(&total_stats));
    printf("  \"kd\": %.4f,\n", stats_kd(&total_stats));
    printf("  \"self_kills\": %d,\n", total_stats.kills);
    printf("  \"self_deaths\": %d,\n", total_stats.deaths);
    printf("  \"team_kills\": %d,\n", total_stats.kills);
    printf("  \"team_deaths\": %d,\n", total_stats.deaths);
    printf("  \"trade_triggers\": %d,\n", total_stats.trade_triggers);
    printf("  \"callout_rotations\": %d,\n", total_stats.callout_rotations);
    printf("  \"crossfire_locks\": %d,\n", total_stats.crossfire_locks);
    printf("  \"shots_per_match\": %.2f,\n", shots_per_match);
    printf("  \"vis_seen\": %d,\n", any_vis_seen);
    printf("  \"mute_fail\": %d,\n", mute_fail);
    printf("  \"matches\": %d,\n", total_stats.matches);
    printf("  \"opponents\": %d,\n", opponents);
    printf("  \"team_size\": %d,\n", team_size);
    printf("  \"duration_s\": %.1f,\n", (double)duration_s);
    printf("  \"engine\": \"libkn_shared.a\",\n");
    printf("  \"opp_policy_loaded\": %d,\n", bot_policy_is_enabled());
    printf("  \"wr_train\": %.4f,\n", stats_wr(&train_stats));
    printf("  \"wr_heldout\": %.4f,\n", stats_wr(&heldout_stats));
    printf("  \"map_split\": {\n");
    print_split_json("train", &train_stats, 1);
    print_split_json("heldout", &heldout_stats, 1);
    printf("    \"by_tier\": {\n");
    print_split_json("hard", &tier_stats[0], 1);
    print_split_json("expert", &tier_stats[1], 0);
    printf("    }\n");
    printf("  },\n");
    printf("  \"elapsed_ms\": %.1f\n", elapsed_ms);
    printf("}\n");
    if (mute_fail) {
        fprintf(stderr, "kn_arena_bench: FATAL: mute bot detected (shots_per_match == 0.0 in %dv%d with vis=1)\n",
                team_size, opponents);
        return 3;
    }
    return 0;
}
#endif /* KN_ARENA_LIB */
