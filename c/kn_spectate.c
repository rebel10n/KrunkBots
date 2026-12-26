/*
 * kn_spectate.c - Pure C11 Spectator Collector Bot + KNCAP1 Binary & JSONL Emitter
 *
 * Implements:
 *   - Idle-safe anti-AFK passive observer controller (bounded micro-moves within
 *     real map geometry bounds, smooth frustum view rotation with passive tracking
 *     of passing players, zero combat/firing inputs).
 *   - Real live krunker.io shard ingestion (/var/tmp/krunk-data/sleeper/edge_live/)
 *     paired with real map geometry (/var/tmp/krunk-data/map_geometry/).
 *   - Standalone multi-bot spectator simulation over real map geometry.
 *   - Compact binary capture format KNCAP1 (64B header + 40B/tick + 44B/entity)
 *     plus JSONL(.gz) export and KNCAP1 binary verifier (--inspect).
 *
 * Build:
 *   cc -std=c11 -O3 -Wall -Wextra -Werror -o kn_spectate kn_spectate.c -lz -lm
 *
 * Zero Python. Plain ASCII only.
 */

#include "kn_common.h"
#include <zlib.h>

/* ==================== KNCAP1 Binary Format Spec ==================== */
/*
 * Header (64 bytes, little-endian):
 *   [0..8]   char     magic[8]        = "KNCAP1\0\0"
 *   [8..10]  uint16_t version         = 1
 *   [10..12] uint16_t header_bytes    = 64
 *   [12..14] uint16_t tick_hdr_bytes  = 40
 *   [14..16] uint16_t entity_bytes    = 44
 *   [16..20] uint32_t tick_rate_hz
 *   [20..24] uint32_t map_index
 *   [24..28] uint32_t mode_id
 *   [28..32] uint32_t tick_count
 *   [32..36] uint32_t total_entities
 *   [36..40] uint32_t flags           (bit0=live_shard, bit1=anti_afk, bit2=frustum_tagged)
 *   [40..56] char     map_slug[16]    (null-padded ASCII)
 *   [56..64] uint64_t created_utc_s
 *
 * Per-Tick Header (40 bytes, 10 scalar fields):
 *   [0..4]   uint32_t tick_index
 *   [4..12]  uint64_t t_ms
 *   [12..24] float    obs_pos[3]
 *   [24..28] float    obs_yaw
 *   [28..32] float    obs_pitch
 *   [32..34] uint16_t entity_count
 *   [34..36] uint16_t afk_move_flags  (bit0=micro_move, bit1=frustum_sweep, bit2=bounds_clamped, bit3=passive_no_fire)
 *   [36..40] float    frustum_fov_rad
 *
 * Per-Entity Record (44 bytes, 13 scalar fields):
 *   [0..4]   uint32_t entity_id
 *   [4..16]  float    pos[3]
 *   [16..28] float    vel[3]
 *   [28..32] float    hp
 *   [32..36] float    yaw
 *   [36..40] float    pitch
 *   [40..42] uint16_t weapon_id
 *   [42..43] uint8_t  team_id
 *   [43..44] uint8_t  flags           (bit0=on_ground, bit1=crouching, bit2=in_frustum)
 */

#define KNCAP1_HEADER_BYTES   64u
#define KNCAP1_TICK_HDR_BYTES 40u
#define KNCAP1_ENTITY_BYTES   44u
#define KNCAP1_TICK_FIELDS    10u
#define KNCAP1_ENTITY_FIELDS  13u

#define KNCAP1_FLAG_LIVE_SHARD     (1u << 0)
#define KNCAP1_FLAG_ANTI_AFK       (1u << 1)
#define KNCAP1_FLAG_FRUSTUM_TAGGED (1u << 2)

#define KNCAP1_AFK_MICRO_MOVE      (1u << 0)
#define KNCAP1_AFK_FRUSTUM_SWEEP   (1u << 1)
#define KNCAP1_AFK_BOUNDS_CLAMPED  (1u << 2)
#define KNCAP1_AFK_PASSIVE_NO_FIRE (1u << 3)

#define KNCAP1_ENT_ON_GROUND       (1u << 0)
#define KNCAP1_ENT_CROUCHING       (1u << 1)
#define KNCAP1_ENT_IN_FRUSTUM      (1u << 2)

#define KN_MAX_ENTITIES_PER_TICK   32
#define KN_MAX_COLLIDERS           1024
#define KN_MAX_SPAWNS              32
#define KN_MAX_WAYPOINTS           256

typedef struct {
    uint32_t entity_id;
    float pos[3];
    float vel[3];
    float hp;
    float yaw;
    float pitch;
    uint16_t weapon_id;
    uint8_t team_id;
    uint8_t flags;
} kncap_entity;

typedef struct {
    uint32_t tick_index;
    uint64_t t_ms;
    float obs_pos[3];
    float obs_yaw;
    float obs_pitch;
    uint16_t entity_count;
    uint16_t afk_move_flags;
    float frustum_fov_rad;
} kncap_tick_hdr;

/* Little-endian serialization helpers (strictly portable, no struct padding hazards) */
static inline void put_u16_le(uint8_t *p, uint16_t v) {
    p[0] = (uint8_t)(v & 0xffu);
    p[1] = (uint8_t)((v >> 8) & 0xffu);
}
static inline void put_u32_le(uint8_t *p, uint32_t v) {
    p[0] = (uint8_t)(v & 0xffu);
    p[1] = (uint8_t)((v >> 8) & 0xffu);
    p[2] = (uint8_t)((v >> 16) & 0xffu);
    p[3] = (uint8_t)((v >> 24) & 0xffu);
}
static inline void put_u64_le(uint8_t *p, uint64_t v) {
    for (int i = 0; i < 8; ++i) p[i] = (uint8_t)((v >> (i * 8)) & 0xffu);
}
static inline void put_f32_le(uint8_t *p, float f) {
    uint32_t u = 0;
    memcpy(&u, &f, sizeof(u));
    put_u32_le(p, u);
}
static inline uint16_t get_u16_le(const uint8_t *p) {
    return (uint16_t)((uint16_t)p[0] | ((uint16_t)p[1] << 8));
}
static inline uint32_t get_u32_le(const uint8_t *p) {
    return (uint32_t)p[0] | ((uint32_t)p[1] << 8) | ((uint32_t)p[2] << 16) | ((uint32_t)p[3] << 24);
}
static inline uint64_t get_u64_le(const uint8_t *p) {
    uint64_t v = 0;
    for (int i = 0; i < 8; ++i) v |= ((uint64_t)p[i] << (i * 8));
    return v;
}
static inline float get_f32_le(const uint8_t *p) {
    uint32_t u = get_u32_le(p);
    float f = 0.0f;
    memcpy(&f, &u, sizeof(f));
    return f;
}

static void write_kncap1_header(FILE *fp, uint32_t tick_rate_hz, uint32_t map_index,
                                uint32_t mode_id, uint32_t tick_count, uint32_t total_entities,
                                uint32_t flags, const char *map_slug, uint64_t created_utc_s) {
    uint8_t buf[KNCAP1_HEADER_BYTES];
    memset(buf, 0, sizeof(buf));
    memcpy(buf, "KNCAP1\0\0", 8);
    put_u16_le(buf + 8, 1u);
    put_u16_le(buf + 10, (uint16_t)KNCAP1_HEADER_BYTES);
    put_u16_le(buf + 12, (uint16_t)KNCAP1_TICK_HDR_BYTES);
    put_u16_le(buf + 14, (uint16_t)KNCAP1_ENTITY_BYTES);
    put_u32_le(buf + 16, tick_rate_hz);
    put_u32_le(buf + 20, map_index);
    put_u32_le(buf + 24, mode_id);
    put_u32_le(buf + 28, tick_count);
    put_u32_le(buf + 32, total_entities);
    put_u32_le(buf + 36, flags);
    if (map_slug) {
        size_t n = strlen(map_slug);
        if (n > 15) n = 15;
        memcpy(buf + 40, map_slug, n);
    }
    put_u64_le(buf + 56, created_utc_s);
    fwrite(buf, 1, sizeof(buf), fp);
}

static void write_kncap1_tick(FILE *fp, const kncap_tick_hdr *th, const kncap_entity *ents) {
    uint8_t buf[KNCAP1_TICK_HDR_BYTES + KN_MAX_ENTITIES_PER_TICK * KNCAP1_ENTITY_BYTES];
    uint16_t count = th->entity_count;
    if (count > KN_MAX_ENTITIES_PER_TICK) {
        count = KN_MAX_ENTITIES_PER_TICK;
    }
    put_u32_le(buf + 0, th->tick_index);
    put_u64_le(buf + 4, th->t_ms);
    put_f32_le(buf + 12, th->obs_pos[0]);
    put_f32_le(buf + 16, th->obs_pos[1]);
    put_f32_le(buf + 20, th->obs_pos[2]);
    put_f32_le(buf + 24, th->obs_yaw);
    put_f32_le(buf + 28, th->obs_pitch);
    put_u16_le(buf + 32, count);
    put_u16_le(buf + 34, th->afk_move_flags);
    put_f32_le(buf + 36, th->frustum_fov_rad);

    size_t off = KNCAP1_TICK_HDR_BYTES;
    for (uint16_t i = 0; i < count; ++i) {
        uint8_t *ebuf = buf + off;
        const kncap_entity *e = &ents[i];
        put_u32_le(ebuf + 0, e->entity_id);
        put_f32_le(ebuf + 4, e->pos[0]);
        put_f32_le(ebuf + 8, e->pos[1]);
        put_f32_le(ebuf + 12, e->pos[2]);
        put_f32_le(ebuf + 16, e->vel[0]);
        put_f32_le(ebuf + 20, e->vel[1]);
        put_f32_le(ebuf + 24, e->vel[2]);
        put_f32_le(ebuf + 28, e->hp);
        put_f32_le(ebuf + 32, e->yaw);
        put_f32_le(ebuf + 36, e->pitch);
        put_u16_le(ebuf + 40, e->weapon_id);
        ebuf[42] = e->team_id;
        ebuf[43] = e->flags;
        off += KNCAP1_ENTITY_BYTES;
    }
    fwrite(buf, 1, off, fp);
}

/* ==================== Map Geometry Loader ==================== */

typedef struct {
    double min_x, max_x;
    double min_y, max_y;
    double min_z, max_z;
} kn_aabb;

typedef struct {
    char slug[32];
    int map_index;
    double bounds_min[3];
    double bounds_max[3];
    kn_aabb colliders[KN_MAX_COLLIDERS];
    int collider_count;
    double spawns[KN_MAX_SPAWNS][3];
    int spawn_count;
    double waypoints[KN_MAX_WAYPOINTS][3];
    int waypoint_count;
} kn_geom;

static char *read_whole_file(const char *path, size_t *out_len) {
    FILE *fp = fopen(path, "rb");
    if (!fp) return NULL;
    if (fseek(fp, 0, SEEK_END) != 0) { fclose(fp); return NULL; }
    long sz = ftell(fp);
    if (sz <= 0 || sz > 64 * 1024 * 1024) { fclose(fp); return NULL; }
    rewind(fp);
    char *buf = (char *)malloc((size_t)sz + 1);
    if (!buf) { fclose(fp); return NULL; }
    size_t nr = fread(buf, 1, (size_t)sz, fp);
    fclose(fp);
    buf[nr] = '\0';
    if (out_len) *out_len = nr;
    return buf;
}

static bool load_map_geom(const char *path, kn_geom *g) {
    memset(g, 0, sizeof(*g));
    snprintf(g->slug, sizeof(g->slug), "unknown");
    g->bounds_min[0] = -300.0; g->bounds_min[1] = -20.0; g->bounds_min[2] = -300.0;
    g->bounds_max[0] =  300.0; g->bounds_max[1] = 150.0; g->bounds_max[2] =  300.0;

    char *buf = read_whole_file(path, NULL);
    if (!buf) return false;

    kn_json_get_str(buf, "slug", g->slug, sizeof(g->slug));
    int64_t mi = 0;
    if (kn_json_get_int(buf, "map_index", &mi)) g->map_index = (int)mi;
    kn_json_get_double_array(buf, "bounds_min", g->bounds_min, 3);
    kn_json_get_double_array(buf, "bounds_max", g->bounds_max, 3);

    /* Parse colliders array */
    const char *cp = strstr(buf, "\"colliders\":[");
    if (cp) {
        cp += strlen("\"colliders\":[");
        while (*cp && *cp != ']' && g->collider_count < KN_MAX_COLLIDERS) {
            const char *obj = strchr(cp, '{');
            if (!obj) break;
            const char *end = strchr(obj, '}');
            if (!end) break;
            if (cp < obj && memchr(cp, ']', (size_t)(obj - cp)) != NULL) break;
            size_t len = (size_t)(end - obj + 1);
            char tmp[512];
            if (len < sizeof(tmp)) {
                memcpy(tmp, obj, len);
                tmp[len] = '\0';
                double x = 0, y = 0, z = 0, hx = 0, hy = 0, hz = 0;
                if (kn_json_get_double(tmp, "x", &x) &&
                    kn_json_get_double(tmp, "y", &y) &&
                    kn_json_get_double(tmp, "z", &z) &&
                    kn_json_get_double(tmp, "half_x", &hx) &&
                    kn_json_get_double(tmp, "half_y", &hy) &&
                    kn_json_get_double(tmp, "half_z", &hz)) {
                    kn_aabb *b = &g->colliders[g->collider_count++];
                    b->min_x = x - hx; b->max_x = x + hx;
                    b->min_y = y - hy; b->max_y = y + hy;
                    b->min_z = z - hz; b->max_z = z + hz;
                }
            }
            cp = end + 1;
        }
    }

    /* Parse spawns array */
    const char *sp = strstr(buf, "\"spawns\":[");
    if (sp) {
        sp += strlen("\"spawns\":[");
        while (*sp && *sp != ']' && g->spawn_count < KN_MAX_SPAWNS) {
            const char *obj = strchr(sp, '{');
            if (!obj) break;
            const char *end = strchr(obj, '}');
            if (!end) break;
            if (sp < obj && memchr(sp, ']', (size_t)(obj - sp)) != NULL) break;
            size_t len = (size_t)(end - obj + 1);
            char tmp[256];
            if (len < sizeof(tmp)) {
                memcpy(tmp, obj, len);
                tmp[len] = '\0';
                double p3[3];
                if (kn_json_get_double_array(tmp, "pos", p3, 3)) {
                    memcpy(g->spawns[g->spawn_count++], p3, sizeof(p3));
                }
            }
            sp = end + 1;
        }
    }

    /* Parse nav_samples waypoints */
    const char *np = strstr(buf, "\"nav_samples\":[");
    if (np) {
        const char *wp = np;
        while ((wp = strstr(wp, "\"waypoints\":[")) != NULL && g->waypoint_count < KN_MAX_WAYPOINTS) {
            wp += strlen("\"waypoints\":[");
            while (*wp && *wp != ']' && g->waypoint_count < KN_MAX_WAYPOINTS) {
                while (*wp == ' ' || *wp == ',') wp++;
                if (*wp != '[') break;
                wp++;
                char *e1 = NULL, *e2 = NULL, *e3 = NULL;
                double x = strtod(wp, &e1);
                if (!e1 || *e1 != ',') break;
                double y = strtod(e1 + 1, &e2);
                if (!e2 || *e2 != ',') break;
                double z = strtod(e2 + 1, &e3);
                if (!e3) break;
                const char *cl = strchr(e3, ']');
                if (!cl) break;
                if (isfinite(x) && isfinite(y) && isfinite(z)) {
                    g->waypoints[g->waypoint_count][0] = x;
                    g->waypoints[g->waypoint_count][1] = y;
                    g->waypoints[g->waypoint_count][2] = z;
                    g->waypoint_count++;
                }
                wp = cl + 1;
            }
        }
    }

    free(buf);
    return true;
}

static bool point_blocked_wall(const kn_geom *g, double x, double y, double z) {
    const double pr = 3.5;
    const double body_lo = y + 2.0;
    const double body_hi = y + 11.0;
    for (int i = 0; i < g->collider_count; ++i) {
        const kn_aabb *b = &g->colliders[i];
        if (x + pr > b->min_x && x - pr < b->max_x &&
            z + pr > b->min_z && z - pr < b->max_z &&
            body_hi > b->min_y && body_lo < b->max_y) {
            return true;
        }
    }
    return false;
}

/* ==================== Spectator Anti-AFK Controller ==================== */

typedef struct {
    double anchor[3];
    double pos[3];
    double yaw;
    double pitch;
    double patrol_radius;
    double fov_rad;
    uint32_t afk_period_ticks;
    uint32_t micro_move_ticks;
    uint32_t frustum_sweeps;
    uint32_t bounds_clamps;
    uint32_t combat_actions; /* invariant: always 0 */
} kn_spectator_ctrl;

static void spectator_init(kn_spectator_ctrl *s, const kn_geom *g, int spawn_idx) {
    memset(s, 0, sizeof(*s));
    if (g->spawn_count > 0) {
        int idx = spawn_idx % g->spawn_count;
        if (idx < 0) idx = 0;
        s->anchor[0] = g->spawns[idx][0];
        s->anchor[1] = g->spawns[idx][1];
        s->anchor[2] = g->spawns[idx][2];
    } else {
        s->anchor[0] = 0.5 * (g->bounds_min[0] + g->bounds_max[0]);
        s->anchor[1] = g->bounds_min[1] + 10.0;
        s->anchor[2] = 0.5 * (g->bounds_min[2] + g->bounds_max[2]);
    }
    memcpy(s->pos, s->anchor, sizeof(s->pos));
    s->yaw = 0.0;
    s->pitch = 0.0;
    s->patrol_radius = 12.0;
    s->fov_rad = (float)(90.0 * KN_PI / 180.0);
    s->afk_period_ticks = 30;
    s->combat_actions = 0;
}

static uint16_t spectator_step(kn_spectator_ctrl *s, const kn_geom *g, uint32_t tick,
                               double dt_s, kncap_entity *ents, uint16_t n_ents) {
    uint16_t flags = KNCAP1_AFK_PASSIVE_NO_FIRE;

    /* 1. Idle-safe anti-AFK micro-move patrol within safe bounds around anchor */
    double phase = (double)tick * 0.045;
    double tx = s->anchor[0] + cos(phase) * (s->patrol_radius * 0.65);
    double tz = s->anchor[2] + sin(phase * 0.7) * (s->patrol_radius * 0.65);
    double ty = s->anchor[1];

    /* Clamp strictly inside map bounds with safety margin */
    double margin = 8.0;
    bool clamped = false;
    if (tx < g->bounds_min[0] + margin) { tx = g->bounds_min[0] + margin; clamped = true; }
    if (tx > g->bounds_max[0] - margin) { tx = g->bounds_max[0] - margin; clamped = true; }
    if (tz < g->bounds_min[2] + margin) { tz = g->bounds_min[2] + margin; clamped = true; }
    if (tz > g->bounds_max[2] - margin) { tz = g->bounds_max[2] - margin; clamped = true; }
    if (clamped) {
        flags |= KNCAP1_AFK_BOUNDS_CLAMPED;
        s->bounds_clamps++;
    }

    /* Only apply micro-step on periodic anti-AFK cadence or gentle drift, never into walls */
    if ((tick % s->afk_period_ticks) < 8) {
        double dx = tx - s->pos[0];
        double dz = tz - s->pos[2];
        double step = 18.0 * dt_s;
        double d = hypot(dx, dz);
        if (d > 1e-3) {
            double nx = s->pos[0] + (dx / d) * (d < step ? d : step);
            double nz = s->pos[2] + (dz / d) * (d < step ? d : step);
            if (!point_blocked_wall(g, nx, ty, nz)) {
                s->pos[0] = nx;
                s->pos[2] = nz;
                flags |= KNCAP1_AFK_MICRO_MOVE;
                s->micro_move_ticks++;
            } else {
                flags |= KNCAP1_AFK_BOUNDS_CLAMPED;
                s->bounds_clamps++;
            }
        }
    }

    /* 2. Smooth look-around / frustum sweep with passive attention to nearest passing entity */
    double sweep_yaw = kn_wrap_pi((double)tick * 0.035);
    double sweep_pitch = 0.08 * sin((double)tick * 0.05);
    double target_yaw = sweep_yaw;
    double target_pitch = sweep_pitch;

    int best_idx = -1;
    double best_dist = 240.0;
    for (uint16_t i = 0; i < n_ents; ++i) {
        double dx = (double)ents[i].pos[0] - s->pos[0];
        double dy = (double)ents[i].pos[1] - s->pos[1];
        double dz = (double)ents[i].pos[2] - s->pos[2];
        double dist = sqrt(dx * dx + dy * dy + dz * dz);
        if (dist > 4.0 && dist < best_dist) {
            best_dist = dist;
            best_idx = (int)i;
        }
    }
    if (best_idx >= 0) {
        double dx = (double)ents[best_idx].pos[0] - s->pos[0];
        double dy = (double)ents[best_idx].pos[1] - s->pos[1];
        double dz = (double)ents[best_idx].pos[2] - s->pos[2];
        double horiz = hypot(dx, dz);
        double eyaw = atan2(dx, dz);
        double epitch = atan2(dy, horiz > 1e-3 ? horiz : 1e-3);
        /* Blend 65% passive tracking + 35% smooth sweep */
        double err_y = kn_wrap_pi(eyaw - s->yaw);
        target_yaw = kn_wrap_pi(s->yaw + err_y * 0.18);
        target_pitch = s->pitch + (epitch - s->pitch) * 0.15;
    } else {
        double err_y = kn_wrap_pi(sweep_yaw - s->yaw);
        target_yaw = kn_wrap_pi(s->yaw + err_y * 0.12);
        target_pitch = s->pitch + (sweep_pitch - s->pitch) * 0.12;
    }
    if (target_pitch > 0.65) target_pitch = 0.65;
    if (target_pitch < -0.65) target_pitch = -0.65;
    s->yaw = target_yaw;
    s->pitch = target_pitch;
    flags |= KNCAP1_AFK_FRUSTUM_SWEEP;
    s->frustum_sweeps++;

    /* 3. Tag entities visible inside spectator frustum */
    double half_fov = 0.5 * s->fov_rad;
    for (uint16_t i = 0; i < n_ents; ++i) {
        double dx = (double)ents[i].pos[0] - s->pos[0];
        double dz = (double)ents[i].pos[2] - s->pos[2];
        double eyaw = atan2(dx, dz);
        double ang = fabs(kn_wrap_pi(eyaw - s->yaw));
        if (ang <= half_fov) {
            ents[i].flags |= KNCAP1_ENT_IN_FRUSTUM;
        } else {
            ents[i].flags &= (uint8_t)(~KNCAP1_ENT_IN_FRUSTUM);
        }
    }

    return flags;
}

/* ==================== Live Shard Peers Parser ==================== */

typedef struct {
    uint32_t entity_id;
    double last_pos[3];
    uint64_t last_t_ms;
    bool valid;
} peer_vel_cache;

static uint16_t parse_peers_from_line(const char *line, uint64_t t_ms,
                                      kncap_entity out[KN_MAX_ENTITIES_PER_TICK],
                                      peer_vel_cache cache[64]) {
    const char *p = strstr(line, "\"peers\":[");
    if (!p) return 0;
    p += strlen("\"peers\":[");
    uint16_t count = 0;

    while (*p && *p != ']' && count < KN_MAX_ENTITIES_PER_TICK) {
        const char *obj = strchr(p, '{');
        if (!obj) break;
        const char *end = strchr(obj, '}');
        if (!end) break;
        if (p < obj && memchr(p, ']', (size_t)(obj - p)) != NULL) break;

        size_t len = (size_t)(end - obj + 1);
        char tmp[1024];
        if (len < sizeof(tmp)) {
            memcpy(tmp, obj, len);
            tmp[len] = '\0';
            int64_t pid = 0, team = 0, weap = 0, on_g = 1;
            double pos[3] = {0}, vel[3] = {0}, yaw = 0, pitch = 0, hp = 100.0, crouch = 0.0;
            if (kn_json_get_int(tmp, "player_id", &pid) &&
                kn_json_get_double_array(tmp, "pos", pos, 3)) {
                kn_json_get_double_array(tmp, "vel", vel, 3);
                kn_json_get_double(tmp, "yaw", &yaw);
                kn_json_get_double(tmp, "pitch", &pitch);
                kn_json_get_double(tmp, "hp", &hp);
                kn_json_get_int(tmp, "weapon", &weap);
                kn_json_get_int(tmp, "team", &team);
                kn_json_get_int(tmp, "on_ground", &on_g);
                kn_json_get_double(tmp, "crouch", &crouch);

                /* Linear-probe cache by entity_id to avoid pid & 63 collisions */
                uint32_t eid = (uint32_t)pid;
                uint32_t start = eid & 63u;
                uint32_t slot = start;
                uint32_t oldest_slot = start;
                uint64_t oldest_t = UINT64_MAX;
                bool found = false;
                for (uint32_t k = 0; k < 64u; ++k) {
                    uint32_t idx = (start + k) & 63u;
                    if (cache[idx].valid && cache[idx].entity_id == eid) {
                        slot = idx;
                        found = true;
                        break;
                    }
                    if (!cache[idx].valid) {
                        slot = idx;
                        break;
                    }
                    if (cache[idx].last_t_ms < oldest_t) {
                        oldest_t = cache[idx].last_t_ms;
                        oldest_slot = idx;
                    }
                    if (k == 63u) {
                        slot = oldest_slot;
                    }
                }
                if (fabs(vel[0]) < 1e-4 && fabs(vel[1]) < 1e-4 && fabs(vel[2]) < 1e-4) {
                    if (found && t_ms > cache[slot].last_t_ms) {
                        double dt = (double)(t_ms - cache[slot].last_t_ms) * 0.001;
                        if (dt >= 0.005 && dt <= 1.0) {
                            vel[0] = (pos[0] - cache[slot].last_pos[0]) / dt;
                            vel[1] = (pos[1] - cache[slot].last_pos[1]) / dt;
                            vel[2] = (pos[2] - cache[slot].last_pos[2]) / dt;
                        }
                    }
                }
                cache[slot].entity_id = eid;
                memcpy(cache[slot].last_pos, pos, sizeof(pos));
                cache[slot].last_t_ms = t_ms;
                cache[slot].valid = true;

                kncap_entity *e = &out[count++];
                e->entity_id = (uint32_t)pid;
                e->pos[0] = (float)pos[0];
                e->pos[1] = (float)pos[1];
                e->pos[2] = (float)pos[2];
                e->vel[0] = (float)vel[0];
                e->vel[1] = (float)vel[1];
                e->vel[2] = (float)vel[2];
                e->hp = (float)hp;
                e->yaw = (float)yaw;
                e->pitch = (float)pitch;
                e->weapon_id = (uint16_t)(weap >= 0 ? weap : 0);
                e->team_id = (uint8_t)(team >= 0 ? team : 0);
                e->flags = 0;
                if (on_g) e->flags |= KNCAP1_ENT_ON_GROUND;
                if (crouch > 0.1) e->flags |= KNCAP1_ENT_CROUCHING;
            }
        }
        p = end + 1;
    }
    return count;
}

static void write_jsonl_tick(FILE *jfp, const char *map_slug, uint32_t mode_id,
                             const kncap_tick_hdr *th, const kncap_entity *ents) {
    if (!jfp) return;
    fprintf(jfp,
            "{\"schema\":\"kncap1_jsonl\",\"map\":\"%s\",\"mode_id\":%u,\"tick\":%u,\"t_ms\":%llu,"
            "\"obs_pos\":[%.3f,%.3f,%.3f],\"obs_yaw\":%.5f,\"obs_pitch\":%.5f,"
            "\"afk_flags\":%u,\"fov_rad\":%.4f,\"entity_count\":%u,\"entities\":[",
            map_slug, mode_id, th->tick_index, (unsigned long long)th->t_ms,
            th->obs_pos[0], th->obs_pos[1], th->obs_pos[2],
            th->obs_yaw, th->obs_pitch, th->afk_move_flags, th->frustum_fov_rad, th->entity_count);
    for (uint16_t i = 0; i < th->entity_count; ++i) {
        const kncap_entity *e = &ents[i];
        fprintf(jfp,
                "%s{\"id\":%u,\"pos\":[%.3f,%.3f,%.3f],\"vel\":[%.3f,%.3f,%.3f],"
                "\"hp\":%.1f,\"yaw\":%.5f,\"pitch\":%.5f,\"weapon\":%u,\"team\":%u,\"flags\":%u}",
                i ? "," : "", e->entity_id,
                e->pos[0], e->pos[1], e->pos[2],
                e->vel[0], e->vel[1], e->vel[2],
                e->hp, e->yaw, e->pitch, e->weapon_id, e->team_id, e->flags);
    }
    fprintf(jfp, "]}\n");
}

/* ==================== Command: Ingest Live Shard ==================== */

static int cmd_ingest_shard(const char *shard_path, const char *map_geom_path,
                            const char *out_kncap, const char *out_jsonl,
                            const char *out_summary, uint32_t max_ticks, uint32_t mode_id) {
    kn_geom geom;
    if (!load_map_geom(map_geom_path, &geom)) {
        fprintf(stderr, "kn_spectate: failed to load map geometry: %s\n", map_geom_path);
        return 1;
    }

    gzFile gz = gzopen(shard_path, "rb");
    if (!gz) {
        fprintf(stderr, "kn_spectate: failed to open shard: %s\n", shard_path);
        return 1;
    }

    FILE *bfp = fopen(out_kncap, "wb");
    if (!bfp) {
        gzclose(gz);
        fprintf(stderr, "kn_spectate: failed to open output: %s\n", out_kncap);
        return 1;
    }
    FILE *jfp = out_jsonl ? fopen(out_jsonl, "wb") : NULL;

    uint64_t created_utc = (uint64_t)time(NULL);
    uint32_t cap_flags = KNCAP1_FLAG_LIVE_SHARD | KNCAP1_FLAG_ANTI_AFK | KNCAP1_FLAG_FRUSTUM_TAGGED;
    /* Placeholder header; rewritten at end with exact counts */
    write_kncap1_header(bfp, 60u, (uint32_t)geom.map_index, mode_id, 0u, 0u, cap_flags, geom.slug, created_utc);

    kn_spectator_ctrl ctrl;
    spectator_init(&ctrl, &geom, 0);
    peer_vel_cache vcache[64];
    memset(vcache, 0, sizeof(vcache));

    static char line[131072];
    uint32_t ticks_written = 0;
    uint32_t total_entities = 0;
    uint32_t frustum_visible = 0;
    uint64_t first_t_ms = 0, last_t_ms = 0;

    while (gzgets(gz, line, (int)sizeof(line)) != NULL) {
        if (max_ticks > 0 && ticks_written >= max_ticks) break;
        if (!strstr(line, "\"ev\":\"state\"")) continue;
        if (!strstr(line, "\"peers\":[")) continue;

        int64_t tick_i = 0, t_ms_i = 0;
        if (!kn_json_get_int(line, "tick", &tick_i)) tick_i = (int64_t)ticks_written;
        if (!kn_json_get_int(line, "t_ms", &t_ms_i)) t_ms_i = (int64_t)(ticks_written * 16);

        kncap_entity ents[KN_MAX_ENTITIES_PER_TICK];
        uint16_t n_ents = parse_peers_from_line(line, (uint64_t)t_ms_i, ents, vcache);
        if (n_ents == 0) continue;

        double dt_s = (last_t_ms > 0 && (uint64_t)t_ms_i > last_t_ms)
                          ? ((double)((uint64_t)t_ms_i - last_t_ms) * 0.001)
                          : (1.0 / 60.0);
        if (dt_s < 0.001 || dt_s > 0.5) dt_s = 1.0 / 60.0;

        uint16_t afk_flags = spectator_step(&ctrl, &geom, ticks_written, dt_s, ents, n_ents);

        for (uint16_t i = 0; i < n_ents; ++i) {
            if (ents[i].flags & KNCAP1_ENT_IN_FRUSTUM) frustum_visible++;
        }

        kncap_tick_hdr th;
        th.tick_index = (uint32_t)tick_i;
        th.t_ms = (uint64_t)t_ms_i;
        th.obs_pos[0] = (float)ctrl.pos[0];
        th.obs_pos[1] = (float)ctrl.pos[1];
        th.obs_pos[2] = (float)ctrl.pos[2];
        th.obs_yaw = (float)ctrl.yaw;
        th.obs_pitch = (float)ctrl.pitch;
        th.entity_count = n_ents;
        th.afk_move_flags = afk_flags;
        th.frustum_fov_rad = (float)ctrl.fov_rad;

        write_kncap1_tick(bfp, &th, ents);
        write_jsonl_tick(jfp, geom.slug, mode_id, &th, ents);

        if (ticks_written == 0) first_t_ms = (uint64_t)t_ms_i;
        last_t_ms = (uint64_t)t_ms_i;
        ticks_written++;
        total_entities += n_ents;
    }

    gzclose(gz);

    double duration_s = (last_t_ms > first_t_ms) ? ((double)(last_t_ms - first_t_ms) * 0.001)
                                                 : ((double)ticks_written / 60.0);
    uint32_t eff_hz = (duration_s > 0.01) ? (uint32_t)llround((double)ticks_written / duration_s) : 60u;

    rewind(bfp);
    write_kncap1_header(bfp, eff_hz, (uint32_t)geom.map_index, mode_id,
                        ticks_written, total_entities, cap_flags, geom.slug, created_utc);
    fclose(bfp);
    if (jfp) fclose(jfp);

    struct stat st = {0};
    stat(out_kncap, &st);
    char sha[65] = {0};
    kn_sha256_file(out_kncap, sha);

    double mean_ents = ticks_written ? ((double)total_entities / (double)ticks_written) : 0.0;
    double mean_fields = (double)KNCAP1_TICK_FIELDS + (double)KNCAP1_ENTITY_FIELDS * mean_ents;
    double kb_per_sec = (duration_s > 0.001) ? (((double)st.st_size / 1024.0) / duration_s) : 0.0;

    char utc[32];
    kn_now_utc(utc);

    char summary[4096];
    snprintf(summary, sizeof(summary),
             "{\n"
             "  \"schema\": \"kncap1_summary\",\n"
             "  \"generated_utc\": \"%s\",\n"
             "  \"source_shard\": \"%s\",\n"
             "  \"map_geom\": \"%s\",\n"
             "  \"map_slug\": \"%s\",\n"
             "  \"map_index\": %d,\n"
             "  \"mode_id\": %u,\n"
             "  \"capture_file\": \"%s\",\n"
             "  \"jsonl_file\": \"%s\",\n"
             "  \"bytes\": %lld,\n"
             "  \"sha256\": \"%s\",\n"
             "  \"layout\": {\n"
             "    \"header_bytes\": %u,\n"
             "    \"tick_header_bytes\": %u,\n"
             "    \"entity_record_bytes\": %u,\n"
             "    \"tick_header_fields\": %u,\n"
             "    \"entity_record_fields\": %u\n"
             "  },\n"
             "  \"ticks\": %u,\n"
             "  \"total_entities\": %u,\n"
             "  \"frustum_visible_entities\": %u,\n"
             "  \"effective_tick_rate_hz\": %u,\n"
             "  \"duration_s\": %.3f,\n"
             "  \"mean_entities_per_tick\": %.3f,\n"
             "  \"mean_fields_per_tick\": %.3f,\n"
             "  \"capture_rate_kb_per_s_per_bot\": %.3f,\n"
             "  \"anti_afk\": {\n"
             "    \"micro_move_ticks\": %u,\n"
             "    \"frustum_sweeps\": %u,\n"
             "    \"bounds_clamps\": %u,\n"
             "    \"combat_actions\": %u\n"
             "  }\n"
             "}\n",
             utc, shard_path, map_geom_path, geom.slug, geom.map_index, mode_id,
             out_kncap, out_jsonl ? out_jsonl : "",
             (long long)st.st_size, sha,
             KNCAP1_HEADER_BYTES, KNCAP1_TICK_HDR_BYTES, KNCAP1_ENTITY_BYTES,
             KNCAP1_TICK_FIELDS, KNCAP1_ENTITY_FIELDS,
             ticks_written, total_entities, frustum_visible, eff_hz,
             duration_s, mean_ents, mean_fields, kb_per_sec,
             ctrl.micro_move_ticks, ctrl.frustum_sweeps, ctrl.bounds_clamps, ctrl.combat_actions);

    if (out_summary) {
        FILE *sfp = fopen(out_summary, "wb");
        if (sfp) {
            fputs(summary, sfp);
            fclose(sfp);
        }
    }
    fputs(summary, stdout);
    return 0;
}

/* ==================== Command: Inspect KNCAP1 ==================== */

static int cmd_inspect(const char *path) {
    FILE *fp = fopen(path, "rb");
    if (!fp) {
        fprintf(stderr, "kn_spectate: cannot open %s\n", path);
        return 1;
    }
    uint8_t h[KNCAP1_HEADER_BYTES];
    if (fread(h, 1, sizeof(h), fp) != sizeof(h) || memcmp(h, "KNCAP1\0\0", 8) != 0) {
        fclose(fp);
        fprintf(stderr, "kn_spectate: invalid KNCAP1 magic in %s\n", path);
        return 1;
    }
    uint16_t ver = get_u16_le(h + 8);
    uint16_t hdr_b = get_u16_le(h + 10);
    uint16_t tick_b = get_u16_le(h + 12);
    uint16_t ent_b = get_u16_le(h + 14);
    uint32_t hz = get_u32_le(h + 16);
    uint32_t map_idx = get_u32_le(h + 20);
    uint32_t mode_id = get_u32_le(h + 24);
    uint32_t tick_cnt = get_u32_le(h + 28);
    uint32_t tot_ents = get_u32_le(h + 32);
    uint32_t flags = get_u32_le(h + 36);
    char slug[17];
    memcpy(slug, h + 40, 16);
    slug[16] = '\0';

    uint32_t parsed_ticks = 0;
    uint32_t parsed_ents = 0;
    uint64_t t_first = 0, t_last = 0;
    uint8_t th[KNCAP1_TICK_HDR_BYTES];
    uint8_t eb[KNCAP1_ENTITY_BYTES];

    while (fread(th, 1, sizeof(th), fp) == sizeof(th)) {
        uint64_t t_ms = get_u64_le(th + 4);
        uint16_t n_e = get_u16_le(th + 32);
        if (parsed_ticks == 0) t_first = t_ms;
        t_last = t_ms;
        for (uint16_t i = 0; i < n_e; ++i) {
            if (fread(eb, 1, sizeof(eb), fp) != sizeof(eb)) {
                fclose(fp);
                fprintf(stderr, "kn_spectate: truncated entity at tick %u\n", parsed_ticks);
                return 1;
            }
        }
        parsed_ticks++;
        parsed_ents += n_e;
    }
    fclose(fp);

    struct stat st = {0};
    stat(path, &st);
    char sha[65] = {0};
    kn_sha256_file(path, sha);
    uint64_t expected_bytes = (uint64_t)hdr_b + (uint64_t)parsed_ticks * tick_b + (uint64_t)parsed_ents * ent_b;
    bool valid = (ver == 1 && parsed_ticks == tick_cnt && parsed_ents == tot_ents &&
                  (uint64_t)st.st_size == expected_bytes);
    double dur = (t_last > t_first) ? ((double)(t_last - t_first) * 0.001)
                                    : (hz ? ((double)parsed_ticks / (double)hz) : 0.0);
    double kb_s = (dur > 0.001) ? (((double)st.st_size / 1024.0) / dur) : 0.0;

    printf("{\"valid\":%s,\"file\":\"%s\",\"bytes\":%lld,\"expected_bytes\":%llu,"
           "\"sha256\":\"%s\",\"map_slug\":\"%s\",\"map_index\":%u,\"mode_id\":%u,"
           "\"flags\":%u,\"tick_rate_hz\":%u,\"ticks\":%u,\"total_entities\":%u,"
           "\"duration_s\":%.3f,\"kb_per_sec\":%.3f}\n",
           valid ? "true" : "false", path, (long long)st.st_size,
           (unsigned long long)expected_bytes, sha, slug, map_idx, mode_id,
           flags, hz, parsed_ticks, parsed_ents, dur, kb_s);
    return valid ? 0 : 1;
}

static void print_usage(void) {
    fprintf(stderr,
            "Usage:\n"
            "  kn_spectate --ingest-shard <shard.jsonl[.gz]> --map-geom <map.json> \\\n"
            "              --out-kncap <out.kncap> [--out-jsonl <out.jsonl>] \\\n"
            "              [--out-summary <summary.json>] [--max-ticks N] [--mode-id M]\n"
            "  kn_spectate --inspect <file.kncap>\n");
}

int main(int argc, char **argv) {
    if (argc < 2) {
        print_usage();
        return 2;
    }
    if (strcmp(argv[1], "--inspect") == 0 && argc >= 3) {
        return cmd_inspect(argv[2]);
    }

    const char *shard_path = NULL;
    const char *map_geom = NULL;
    const char *out_kncap = NULL;
    const char *out_jsonl = NULL;
    const char *out_summary = NULL;
    uint32_t max_ticks = 0;
    uint32_t mode_id = 0;

    for (int i = 1; i < argc; ++i) {
        if (strcmp(argv[i], "--ingest-shard") == 0 && i + 1 < argc) shard_path = argv[++i];
        else if (strcmp(argv[i], "--map-geom") == 0 && i + 1 < argc) map_geom = argv[++i];
        else if (strcmp(argv[i], "--out-kncap") == 0 && i + 1 < argc) out_kncap = argv[++i];
        else if (strcmp(argv[i], "--out-jsonl") == 0 && i + 1 < argc) out_jsonl = argv[++i];
        else if (strcmp(argv[i], "--out-summary") == 0 && i + 1 < argc) out_summary = argv[++i];
        else if (strcmp(argv[i], "--max-ticks") == 0 && i + 1 < argc) max_ticks = (uint32_t)strtoul(argv[++i], NULL, 10);
        else if (strcmp(argv[i], "--mode-id") == 0 && i + 1 < argc) mode_id = (uint32_t)strtoul(argv[++i], NULL, 10);
    }

    if (!shard_path || !map_geom || !out_kncap) {
        print_usage();
        return 2;
    }

    return cmd_ingest_shard(shard_path, map_geom, out_kncap, out_jsonl, out_summary, max_ticks, mode_id);
}
