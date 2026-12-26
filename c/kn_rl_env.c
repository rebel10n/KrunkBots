/*
 * kn_rl_env.c - Deterministic headless Krunker RL environment in pure C11.
 *
 * Uses the exact same map geometry/LOS engine (c/kn_map_los.c), canonical
 * 48-dim feature normalizer (kn_policy_build_feature_vector in c/kn_policy.c),
 * and KRBOT1 policy core (crates/kr_bot_core) as the live Krunker bot.
 *
 * Supports full Krunker weapon/movement mechanics (14-dim action space) and
 * per-mode objective handlers for all 38 Krunker game modes (mode_id 0..37).
 */

#define _POSIX_C_SOURCE 200809L
#include "kn_rl_env.h"

#include <dirent.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include "kr_bot_core.h"

#define KN_RL_DEFAULT_MAP_DIR "/home/dev/src/KrunkNative/assets/maps/official"
#define KN_RL_PI 3.14159265358979323846
#define KN_RL_TWO_PI 6.28318530717958647692
#define KN_RL_EYE_HEIGHT 9.5
#define KN_RL_CROUCH_EYE_HEIGHT 6.5
#define KN_RL_PLAYER_HEIGHT 11.0
#define KN_RL_PLAYER_RADIUS 3.0
#define KN_RL_RAY_MAX_DIST 25.0
#define KN_RL_MAX_PITCH 0.78
#define KN_RL_AIM_YAW_RATE 3.4
#define KN_RL_AIM_PITCH_RATE 2.6
#define KN_RL_STUCK_TRIGGER_S 0.45
#define KN_RL_DAMAGE_MEMORY_S 2.5
#define KN_RL_STRAFE_PHASE_RATE 2.8

/* Movement physics constants. */
#define KN_RL_GRAVITY 150.0
#define KN_RL_JUMP_VY 52.0
#define KN_RL_GROUND_MAX_SPD 46.0
#define KN_RL_GROUND_ACCEL 260.0
#define KN_RL_GROUND_FRICTION 9.5
#define KN_RL_AIR_ACCEL 55.0
#define KN_RL_SLIDE_DURATION 0.35
#define KN_RL_SLIDE_BOOST 24.0
#define KN_RL_MAX_SLIDE_SPD 115.0
#define KN_RL_SWITCH_COOLDOWN_S 0.25
#define KN_RL_MELEE_COOLDOWN_S 0.45
#define KN_RL_MELEE_RANGE 14.0
#define KN_RL_MELEE_DAMAGE 50.0

/* Weapon class specifications (0..7). */
typedef struct kn_rl_weapon_spec {
    int32_t mag_size;
    double fire_interval_s;
    double reload_time_s;
    double body_damage;
    double headshot_damage;
    double range;
    double hip_spread_rad;
    double ads_spread_rad;
    double move_mult;
} kn_rl_weapon_spec_t;

static const kn_rl_weapon_spec_t k_weapons[KN_RL_NUM_WEAPONS] = {
    /* 0: Sniper */
    {3, 0.90, 1.50, 60.0, 100.0, 1200.0, 0.060, 0.004, 0.96},
    /* 1: Assault Rifle (default primary) */
    {30, 0.10, 1.20, 23.0, 34.0, 700.0, 0.030, 0.008, 1.00},
    /* 2: SMG */
    {34, 0.075, 1.00, 18.0, 27.0, 550.0, 0.036, 0.012, 1.04},
    /* 3: LMG */
    {60, 0.12, 2.20, 20.0, 30.0, 700.0, 0.042, 0.014, 0.86},
    /* 4: Shotgun */
    {2, 0.70, 1.10, 65.0, 95.0, 220.0, 0.075, 0.040, 1.00},
    /* 5: Revolver */
    {6, 0.36, 1.10, 66.0, 99.0, 800.0, 0.025, 0.006, 1.02},
    /* 6: Semi Auto */
    {8, 0.15, 1.20, 51.0, 77.0, 900.0, 0.022, 0.005, 1.00},
    /* 7: Secondary Pistol */
    {10, 0.14, 0.90, 20.0, 30.0, 500.0, 0.032, 0.010, 1.05},
};

static const char *k_mode_names[KN_RL_NUM_MODES] = {
    "ffa",     "tdm",    "point", "ctf",     "bhop",  "hide",  "infect", "race",
    "lms",     "simon",  "gun",   "prop",    "boss",  "clas",  "depo",   "stalk",
    "king",    "oinc",   "trade", "kc",      "def",   "shrp",  "trai",   "raid",
    "blitz",   "dom",    "sdm",   "krank",   "tdf",   "depoffa","car",   "aon",
    "md",      "chs",    "bhffa", "zom",     "imp",   "candy",
};

static const int k_mode_categories[KN_RL_NUM_MODES] = {
    KN_RL_MODE_CAT_SLAYER,      /* 0: ffa */
    KN_RL_MODE_CAT_TEAM_SLAYER, /* 1: tdm */
    KN_RL_MODE_CAT_HARDPOINT,   /* 2: point */
    KN_RL_MODE_CAT_CTF,         /* 3: ctf */
    KN_RL_MODE_CAT_RACE,        /* 4: bhop */
    KN_RL_MODE_CAT_SURVIVAL,    /* 5: hide */
    KN_RL_MODE_CAT_INFECTED,    /* 6: infect */
    KN_RL_MODE_CAT_RACE,        /* 7: race */
    KN_RL_MODE_CAT_SURVIVAL,    /* 8: lms */
    KN_RL_MODE_CAT_ZONE,        /* 9: simon */
    KN_RL_MODE_CAT_SLAYER,      /* 10: gun */
    KN_RL_MODE_CAT_SURVIVAL,    /* 11: prop */
    KN_RL_MODE_CAT_JUGGERNAUT,  /* 12: boss */
    KN_RL_MODE_CAT_SLAYER,      /* 13: clas */
    KN_RL_MODE_CAT_DEPOSIT,     /* 14: depo */
    KN_RL_MODE_CAT_JUGGERNAUT,  /* 15: stalk */
    KN_RL_MODE_CAT_HARDPOINT,   /* 16: king */
    KN_RL_MODE_CAT_SLAYER,      /* 17: oinc */
    KN_RL_MODE_CAT_ZONE,        /* 18: trade */
    KN_RL_MODE_CAT_DEPOSIT,     /* 19: kc */
    KN_RL_MODE_CAT_DEFUSE,      /* 20: def */
    KN_RL_MODE_CAT_SLAYER,      /* 21: shrp */
    KN_RL_MODE_CAT_SURVIVAL,    /* 22: trai */
    KN_RL_MODE_CAT_JUGGERNAUT,  /* 23: raid */
    KN_RL_MODE_CAT_ZONE,        /* 24: blitz */
    KN_RL_MODE_CAT_DOMINATION,  /* 25: dom */
    KN_RL_MODE_CAT_TEAM_SLAYER, /* 26: sdm */
    KN_RL_MODE_CAT_SLAYER,      /* 27: krank */
    KN_RL_MODE_CAT_CTF,         /* 28: tdf */
    KN_RL_MODE_CAT_DEPOSIT,     /* 29: depoffa */
    KN_RL_MODE_CAT_CTF,         /* 30: car */
    KN_RL_MODE_CAT_SLAYER,      /* 31: aon */
    KN_RL_MODE_CAT_SLAYER,      /* 32: md */
    KN_RL_MODE_CAT_SLAYER,      /* 33: chs */
    KN_RL_MODE_CAT_SLAYER,      /* 34: bhffa */
    KN_RL_MODE_CAT_INFECTED,    /* 35: zom */
    KN_RL_MODE_CAT_RACE,        /* 36: imp */
    KN_RL_MODE_CAT_DEPOSIT,     /* 37: candy */
};

const char *kn_rl_mode_name(int mode_id) {
    if (mode_id < 0 || mode_id >= KN_RL_NUM_MODES) return "unknown";
    return k_mode_names[mode_id];
}

int kn_rl_mode_category(int mode_id) {
    if (mode_id < 0 || mode_id >= KN_RL_NUM_MODES) return KN_RL_MODE_CAT_HARDPOINT;
    return k_mode_categories[mode_id];
}

static const kn_rl_weapon_spec_t *rl_weapon_spec(int weapon_id) {
    if (weapon_id < 0 || weapon_id >= KN_RL_NUM_WEAPONS) return &k_weapons[1];
    return &k_weapons[weapon_id];
}

static int32_t rl_effective_mag(int mode_id, int weapon_id) {
    if (mode_id == 17) return 1; /* One in the Chamber */
    int32_t base = rl_weapon_spec(weapon_id)->mag_size;
    if (mode_id == 32) return base * 2; /* Mag Dump */
    return base;
}

/* Deterministic xorshift64* PRNG (matches kn_policy.c / SeededRng). */
static void rl_rng_seed(uint64_t *state, uint64_t seed) {
    *state = (seed == 0) ? 0x9E3779B97F4A7C15ULL : seed;
}

static uint64_t rl_rng_u64(uint64_t *state) {
    uint64_t x = *state;
    x ^= x >> 12;
    x ^= x << 25;
    x ^= x >> 27;
    *state = x;
    return x * 0x2545F4914F6CDD1DULL;
}

static double rl_rng_f64(uint64_t *state) {
    uint64_t v = rl_rng_u64(state) >> 40;
    return (double)(uint32_t)v / 16777216.0;
}

static double rl_rng_range(uint64_t *state, double lo, double hi) {
    return lo + (hi - lo) * rl_rng_f64(state);
}

static double rl_wrap_pi(double d) {
    while (d > KN_RL_PI) d -= KN_RL_TWO_PI;
    while (d < -KN_RL_PI) d += KN_RL_TWO_PI;
    return d;
}

static double rl_clamp(double x, double lo, double hi) {
    if (!isfinite(x)) return 0.0;
    if (x < lo) return lo;
    if (x > hi) return hi;
    return x;
}

static float rl_safe_tanh(float x) {
    if (!isfinite(x)) return 0.0f;
    if (x < -10.0f) x = -10.0f;
    if (x > 10.0f) x = 10.0f;
    return tanhf(x);
}

static float rl_safe_sigmoid(float x) {
    if (!isfinite(x)) return 0.0f;
    if (x < -12.0f) x = -12.0f;
    if (x > 12.0f) x = 12.0f;
    return 1.0f / (1.0f + expf(-x));
}

static int rl_find_map_path(const char *dir, int map_index, char *out_path, size_t cap) {
    char prefix[16];
    snprintf(prefix, sizeof(prefix), "%02d_", map_index);
    size_t plen = strlen(prefix);

    DIR *d = opendir(dir);
    if (!d) return -1;

    struct dirent *ent = NULL;
    int found = 0;
    while ((ent = readdir(d)) != NULL) {
        if (strncmp(ent->d_name, prefix, plen) == 0) {
            size_t nlen = strlen(ent->d_name);
            if (nlen > 5 && strcmp(ent->d_name + nlen - 5, ".json") == 0) {
                int n = snprintf(out_path, cap, "%s/%s", dir, ent->d_name);
                if (n > 0 && (size_t)n < cap) found = 1;
                break;
            }
        }
    }
    closedir(d);
    return found ? 0 : -1;
}

static void rl_col_grid_free(kn_rl_col_grid_t *g) {
    if (g->indices) {
        free(g->indices);
        g->indices = NULL;
    }
    g->count = 0;
    g->built = 0;
}

static void rl_col_grid_build(kn_rl_env_t *env) {
    rl_col_grid_free(&env->col_grid);
    if (!env->map_loaded || env->map.count <= 0) return;

    kn_rl_col_grid_t *g = &env->col_grid;
    double min_x = env->map_center[0] - env->map_half_extents[0] - 8.0;
    double max_x = env->map_center[0] + env->map_half_extents[0] + 8.0;
    double min_z = env->map_center[2] - env->map_half_extents[2] - 8.0;
    double max_z = env->map_center[2] + env->map_half_extents[2] + 8.0;
    double span_x = (max_x - min_x > 1.0) ? (max_x - min_x) : 1.0;
    double span_z = (max_z - min_z > 1.0) ? (max_z - min_z) : 1.0;
    g->min_x = min_x;
    g->min_z = min_z;
    g->inv_cell_x = (double)KN_RL_GRID_DIM / span_x;
    g->inv_cell_z = (double)KN_RL_GRID_DIM / span_z;

    double y0 = env->floor_y + 1.5;
    double y1 = env->floor_y + KN_RL_PLAYER_HEIGHT + 24.0; /* covers jump height */

    int32_t counts[KN_RL_GRID_CELLS];
    memset(counts, 0, sizeof(counts));

    int32_t total = 0;
    for (int i = 0; i < env->map.count; i++) {
        const kn_map_box_t *b = &env->map.boxes[i];
        if (b->max_y <= y0 || b->min_y >= y1) continue;
        int ix0 = (int)floor((b->min_x - min_x) * g->inv_cell_x);
        int ix1 = (int)floor((b->max_x - min_x) * g->inv_cell_x);
        int iz0 = (int)floor((b->min_z - min_z) * g->inv_cell_z);
        int iz1 = (int)floor((b->max_z - min_z) * g->inv_cell_z);
        if (ix1 < 0 || ix0 >= KN_RL_GRID_DIM || iz1 < 0 || iz0 >= KN_RL_GRID_DIM) continue;
        if (ix0 < 0) ix0 = 0;
        if (ix1 >= KN_RL_GRID_DIM) ix1 = KN_RL_GRID_DIM - 1;
        if (iz0 < 0) iz0 = 0;
        if (iz1 >= KN_RL_GRID_DIM) iz1 = KN_RL_GRID_DIM - 1;
        for (int iz = iz0; iz <= iz1; iz++) {
            for (int ix = ix0; ix <= ix1; ix++) {
                counts[iz * KN_RL_GRID_DIM + ix]++;
                total++;
            }
        }
    }

    g->cell_offset[0] = 0;
    for (int c = 0; c < KN_RL_GRID_CELLS; c++) {
        g->cell_offset[c + 1] = g->cell_offset[c] + counts[c];
    }
    g->count = total;
    if (total <= 0) {
        g->built = 1;
        return;
    }

    g->indices = (int32_t *)malloc((size_t)total * sizeof(int32_t));
    if (!g->indices) {
        g->count = 0;
        return;
    }

    int32_t cursor[KN_RL_GRID_CELLS];
    memcpy(cursor, g->cell_offset, sizeof(cursor));
    for (int i = 0; i < env->map.count; i++) {
        const kn_map_box_t *b = &env->map.boxes[i];
        if (b->max_y <= y0 || b->min_y >= y1) continue;
        int ix0 = (int)floor((b->min_x - min_x) * g->inv_cell_x);
        int ix1 = (int)floor((b->max_x - min_x) * g->inv_cell_x);
        int iz0 = (int)floor((b->min_z - min_z) * g->inv_cell_z);
        int iz1 = (int)floor((b->max_z - min_z) * g->inv_cell_z);
        if (ix1 < 0 || ix0 >= KN_RL_GRID_DIM || iz1 < 0 || iz0 >= KN_RL_GRID_DIM) continue;
        if (ix0 < 0) ix0 = 0;
        if (ix1 >= KN_RL_GRID_DIM) ix1 = KN_RL_GRID_DIM - 1;
        if (iz0 < 0) iz0 = 0;
        if (iz1 >= KN_RL_GRID_DIM) iz1 = KN_RL_GRID_DIM - 1;
        for (int iz = iz0; iz <= iz1; iz++) {
            for (int ix = ix0; ix <= ix1; ix++) {
                int cell = iz * KN_RL_GRID_DIM + ix;
                g->indices[cursor[cell]++] = (int32_t)i;
            }
        }
    }
    g->built = 1;
}

static int rl_point_inside_solid(const kn_rl_env_t *env, double x, double y, double z,
                                 double radius);

static void rl_compute_map_bounds(kn_rl_env_t *env) {
    if (!env->map_loaded || env->map.count <= 0) {
        env->map_center[0] = 0.0;
        env->map_center[1] = 0.0;
        env->map_center[2] = 0.0;
        env->map_half_extents[0] = 120.0;
        env->map_half_extents[1] = 40.0;
        env->map_half_extents[2] = 120.0;
        env->floor_y = 0.0;
        rl_col_grid_free(&env->col_grid);
        memset(env->navigable_grid, 1, sizeof(env->navigable_grid));
        env->navigable_cell_count = KN_RL_GRID_CELLS;
        return;
    }

    double min_x = 1e9, max_x = -1e9;
    double min_z = 1e9, max_z = -1e9;
    double floor_sum = 0.0;
    int floor_cnt = 0;
    for (int i = 0; i < env->map.count; i++) {
        const kn_map_box_t *b = &env->map.boxes[i];
        double dx = b->max_x - b->min_x;
        double dz = b->max_z - b->min_z;
        if (dx > 500.0 || dz > 500.0) continue; /* skip giant skybox slabs */
        if (b->min_x < min_x) min_x = b->min_x;
        if (b->max_x > max_x) max_x = b->max_x;
        if (b->min_z < min_z) min_z = b->min_z;
        if (b->max_z > max_z) max_z = b->max_z;
        if (b->min_y >= -20.0 && b->min_y <= 40.0 && (b->max_y - b->min_y) <= 12.0) {
            floor_sum += b->max_y;
            floor_cnt++;
        }
    }
    if (min_x >= max_x || min_z >= max_z) {
        min_x = -120.0;
        max_x = 120.0;
        min_z = -120.0;
        max_z = 120.0;
    }
    env->map_center[0] = 0.5 * (min_x + max_x);
    env->map_center[1] = 0.0;
    env->map_center[2] = 0.5 * (min_z + max_z);
    env->map_half_extents[0] = rl_clamp(0.45 * (max_x - min_x), 45.0, 200.0);
    env->map_half_extents[1] = 40.0;
    env->map_half_extents[2] = rl_clamp(0.45 * (max_z - min_z), 45.0, 200.0);
    env->floor_y = (floor_cnt > 0) ? (floor_sum / (double)floor_cnt) : 0.0;
    if (env->floor_y < -10.0 || env->floor_y > 25.0) env->floor_y = 0.0;
    rl_col_grid_build(env);

    /* Compute real navigable 16x16 map grid cells for map_coverage tracking. */
    memset(env->navigable_grid, 0, sizeof(env->navigable_grid));
    env->navigable_cell_count = 0;
    double gx0 = env->map_center[0] - env->map_half_extents[0];
    double gz0 = env->map_center[2] - env->map_half_extents[2];
    double cell_w = (2.0 * env->map_half_extents[0]) / (double)KN_RL_GRID_DIM;
    double cell_h = (2.0 * env->map_half_extents[2]) / (double)KN_RL_GRID_DIM;
    for (int iz = 0; iz < KN_RL_GRID_DIM; iz++) {
        for (int ix = 0; ix < KN_RL_GRID_DIM; ix++) {
            double cx = gx0 + ((double)ix + 0.5) * cell_w;
            double cz = gz0 + ((double)iz + 0.5) * cell_h;
            int cell = iz * KN_RL_GRID_DIM + ix;
            if (!env->map_loaded || !rl_point_inside_solid(env, cx, env->floor_y, cz, KN_RL_PLAYER_RADIUS)) {
                env->navigable_grid[cell] = 1;
                env->navigable_cell_count++;
            }
        }
    }
    if (env->navigable_cell_count == 0) env->navigable_cell_count = 1;
}

static int rl_pos_to_grid_cell(const kn_rl_env_t *env, double x, double z) {
    double gx0 = env->map_center[0] - env->map_half_extents[0];
    double gz0 = env->map_center[2] - env->map_half_extents[2];
    double span_x = 2.0 * env->map_half_extents[0];
    double span_z = 2.0 * env->map_half_extents[2];
    if (span_x < 1.0) span_x = 1.0;
    if (span_z < 1.0) span_z = 1.0;
    int ix = (int)floor(((x - gx0) / span_x) * (double)KN_RL_GRID_DIM);
    int iz = (int)floor(((z - gz0) / span_z) * (double)KN_RL_GRID_DIM);
    if (ix < 0) ix = 0;
    if (ix >= KN_RL_GRID_DIM) ix = KN_RL_GRID_DIM - 1;
    if (iz < 0) iz = 0;
    if (iz >= KN_RL_GRID_DIM) iz = KN_RL_GRID_DIM - 1;
    return iz * KN_RL_GRID_DIM + ix;
}

size_t kn_rl_env_sizeof(void) {
    return sizeof(kn_rl_env_t);
}

size_t kn_rl_map_sizeof(void) {
    return sizeof(kn_map_t);
}

static inline int rl_box_hits_circle_xz(const kn_map_box_t *b, double x, double z, double radius) {
    if (b->is_cylinder) {
        double cx = 0.5 * (b->min_x + b->max_x);
        double cz = 0.5 * (b->min_z + b->max_z);
        double hx = 0.5 * (b->max_x - b->min_x);
        double hz = 0.5 * (b->max_z - b->min_z);
        double cr = (hx < hz) ? hx : hz;
        double dx = x - cx;
        double dz = z - cz;
        double tot = cr + radius;
        return (dx * dx + dz * dz < tot * tot) ? 1 : 0;
    }
    return (x + radius > b->min_x && x - radius < b->max_x &&
            z + radius > b->min_z && z - radius < b->max_z)
               ? 1
               : 0;
}

static int rl_point_inside_solid(const kn_rl_env_t *env, double x, double y, double z,
                                 double radius) {
    if (!env->map_loaded) return 0;
    double y0 = y + 1.5;
    double y1 = y + KN_RL_PLAYER_HEIGHT - 1.0;

    if (env->col_grid.built && y >= env->floor_y - 0.5 && y <= env->floor_y + 24.0) {
        const kn_rl_col_grid_t *g = &env->col_grid;
        if (g->count == 0) return 0;
        int ix0 = (int)floor((x - radius - g->min_x) * g->inv_cell_x);
        int ix1 = (int)floor((x + radius - g->min_x) * g->inv_cell_x);
        int iz0 = (int)floor((z - radius - g->min_z) * g->inv_cell_z);
        int iz1 = (int)floor((z + radius - g->min_z) * g->inv_cell_z);
        if (ix0 < 0) ix0 = 0;
        if (ix1 >= KN_RL_GRID_DIM) ix1 = KN_RL_GRID_DIM - 1;
        if (iz0 < 0) iz0 = 0;
        if (iz1 >= KN_RL_GRID_DIM) iz1 = KN_RL_GRID_DIM - 1;
        for (int iz = iz0; iz <= iz1; iz++) {
            for (int ix = ix0; ix <= ix1; ix++) {
                int cell = iz * KN_RL_GRID_DIM + ix;
                int32_t beg = g->cell_offset[cell];
                int32_t end = g->cell_offset[cell + 1];
                for (int32_t k = beg; k < end; k++) {
                    const kn_map_box_t *b = &env->map.boxes[g->indices[k]];
                    if (b->max_y <= y0 || b->min_y >= y1) continue;
                    if (rl_box_hits_circle_xz(b, x, z, radius)) {
                        return 1;
                    }
                }
            }
        }
        return 0;
    }

    for (int i = 0; i < env->map.count; i++) {
        const kn_map_box_t *b = &env->map.boxes[i];
        if (b->max_y <= y0 || b->min_y >= y1) continue;
        if (rl_box_hits_circle_xz(b, x, z, radius)) {
            return 1;
        }
    }
    return 0;
}

static void rl_sample_open_point(kn_rl_env_t *env, double out[3]) {
    double cx = env->map_center[0];
    double cz = env->map_center[2];
    double hx = env->map_half_extents[0] * 0.75;
    double hz = env->map_half_extents[2] * 0.75;
    for (int attempt = 0; attempt < 64; attempt++) {
        double x = cx + rl_rng_range(&env->rng_state, -hx, hx);
        double z = cz + rl_rng_range(&env->rng_state, -hz, hz);
        double y = env->floor_y;
        if (!rl_point_inside_solid(env, x, y, z, KN_RL_PLAYER_RADIUS + 1.5)) {
            out[0] = x;
            out[1] = y;
            out[2] = z;
            return;
        }
    }
    out[0] = cx;
    out[1] = env->floor_y;
    out[2] = cz;
}

static int rl_mode_primary_weapon(int mode_id) {
    if (mode_id == 33) return 0; /* Chaos Snipers -> Sniper */
    if (mode_id == 17) return 5; /* One in the Chamber -> Revolver */
    if (mode_id == 31) return 0; /* All or Nothing -> Sniper/knife */
    return 1;                    /* Assault Rifle default */
}

static void rl_init_actor(kn_rl_env_t *env, kn_rl_actor_t *a, int32_t sid, double yaw, int is_boss) {
    double p[3];
    rl_sample_open_point(env, p);
    memset(a, 0, sizeof(*a));
    a->sid = sid;
    a->x = p[0];
    a->y = p[1];
    a->z = p[2];
    a->yaw = rl_wrap_pi(yaw);
    a->pitch = 0.0;
    a->max_hp = is_boss ? 350.0 : 100.0;
    a->hp = a->max_hp;
    a->primary_weapon = rl_mode_primary_weapon(env->mode_id);
    a->secondary_weapon = 7; /* Secondary Pistol */
    a->primary_ammo = rl_effective_mag(env->mode_id, a->primary_weapon);
    a->secondary_ammo = rl_effective_mag(env->mode_id, a->secondary_weapon);
    a->using_secondary = 0;
    a->weapon = a->primary_weapon;
    a->ammo = a->primary_ammo;
    a->max_ammo = a->primary_ammo;
    a->on_ground = 1;
    a->crouching = 0;
    a->ads_active = 0;
    a->alive = 1;
    a->can_slide = 1;
    a->strafe_dir = (rl_rng_f64(&env->rng_state) < 0.5) ? -1.0 : 1.0;
    a->strafe_timer_s = rl_rng_range(&env->rng_state, 0.4, 1.4);
}

static void rl_refresh_enemy_cache(kn_rl_env_t *env) {
    memset(env->enemy_los_cache, 0, sizeof(env->enemy_los_cache));
    memset(env->enemy_dist_sq_cache, 0, sizeof(env->enemy_dist_sq_cache));
    env->enemy_cache_valid = 1;
    if (!env->self.alive) {
        return;
    }
    double self_eye[3] = {
        env->self.x,
        env->self.y + (env->self.crouching ? KN_RL_CROUCH_EYE_HEIGHT : KN_RL_EYE_HEIGHT),
        env->self.z,
    };
    for (int i = 0; i < env->enemy_count && i < KN_RL_MAX_ENEMIES; i++) {
        const kn_rl_actor_t *e = &env->enemies[i];
        if (!e->alive) continue;
        double dx = e->x - env->self.x;
        double dz = e->z - env->self.z;
        double d2 = dx * dx + dz * dz;
        env->enemy_dist_sq_cache[i] = d2;
        if (d2 <= 95.0 * 95.0) {
            double enemy_eye[3] = {e->x, e->y + KN_RL_PLAYER_HEIGHT * 0.78, e->z};
            int blocked = env->map_loaded ? kn_map_segment_blocked(&env->map, self_eye, enemy_eye) : 0;
            env->enemy_los_cache[i] = blocked ? 0u : 1u;
        }
    }
}

static const kn_rl_actor_t *rl_pick_enemy(const kn_rl_env_t *env, int *out_has_los) {
    if (!env->self.alive) {
        *out_has_los = 0;
        return NULL;
    }
    const kn_rl_actor_t *best_vis = NULL;
    double best_vis_d2 = 1e18;
    const kn_rl_actor_t *best_any = NULL;
    double best_any_d2 = 1e18;

    double self_eye[3] = {
        env->self.x,
        env->self.y + (env->self.crouching ? KN_RL_CROUCH_EYE_HEIGHT : KN_RL_EYE_HEIGHT),
        env->self.z,
    };

    for (int i = 0; i < env->enemy_count && i < KN_RL_MAX_ENEMIES; i++) {
        const kn_rl_actor_t *e = &env->enemies[i];
        if (!e->alive) continue;
        double d2;
        int has_los;
        if (env->enemy_cache_valid) {
            d2 = env->enemy_dist_sq_cache[i];
            has_los = env->enemy_los_cache[i] ? 1 : 0;
        } else {
            double dx = e->x - env->self.x;
            double dz = e->z - env->self.z;
            d2 = dx * dx + dz * dz;
            has_los = 0;
            if (d2 <= 95.0 * 95.0) {
                double enemy_eye[3] = {e->x, e->y + KN_RL_PLAYER_HEIGHT * 0.78, e->z};
                int blocked = env->map_loaded ? kn_map_segment_blocked(&env->map, self_eye, enemy_eye) : 0;
                has_los = blocked ? 0 : 1;
            }
        }
        if (d2 < best_any_d2) {
            best_any = e;
            best_any_d2 = d2;
        }
        if (has_los && d2 < best_vis_d2) {
            best_vis = e;
            best_vis_d2 = d2;
        }
    }
    if (best_vis) {
        *out_has_los = 1;
        return best_vis;
    }
    *out_has_los = 0;
    return best_any;
}

static void rl_active_goal_pos(const kn_rl_env_t *env, double out[3]) {
    if (env->mode_category == KN_RL_MODE_CAT_CTF && env->obj_carrying_flag) {
        out[0] = env->obj_secondary_pos[0];
        out[1] = env->obj_secondary_pos[1];
        out[2] = env->obj_secondary_pos[2];
        return;
    }
    if (env->mode_category == KN_RL_MODE_CAT_DOMINATION) {
        int idx = env->dom_active_idx;
        if (idx < 0 || idx >= 3) idx = 0;
        out[0] = env->dom_zones[idx][0];
        out[1] = env->dom_zones[idx][1];
        out[2] = env->dom_zones[idx][2];
        return;
    }
    out[0] = env->obj_pos[0];
    out[1] = env->obj_pos[1];
    out[2] = env->obj_pos[2];
}

/* Populate canonical kn_bot_features_t and call kn_policy_build_feature_vector()
 * directly so env observations share ONE source of truth with c/kn_policy.c. */
static void rl_build_observation(kn_rl_env_t *env, float obs_out[KN_RL_OBS_DIM]) {
    kn_bot_features_t f;
    memset(&f, 0, sizeof(f));

    const kn_rl_weapon_spec_t *ws = rl_weapon_spec(env->self.weapon);

    f.self_pos[0] = (float)env->self.x;
    f.self_pos[1] = (float)env->self.y;
    f.self_pos[2] = (float)env->self.z;
    f.self_vel[0] = (float)env->self.vx;
    f.self_vel[1] = (float)env->self.vy;
    f.self_vel[2] = (float)env->self.vz;
    f.self_speed = (float)hypot(env->self.vx, env->self.vz);
    f.on_ground = env->self.on_ground ? 1 : 0;
    f.crouching = env->self.crouching ? 1 : 0;
    f.slide_timer = (float)env->self.slide_timer;
    f.can_slide = env->self.can_slide ? 1 : 0;
    f.ammo_ratio = (env->self.max_ammo > 0) ? ((float)env->self.ammo / (float)env->self.max_ammo) : 1.0f;
    f.hp_ratio = (env->self.max_hp > 0.0) ? (float)(env->self.hp / env->self.max_hp) : 1.0f;
    f.reload_active = (env->self.reload_timer_s > 0.0) ? 1 : 0;
    f.yaw = (float)env->self.yaw;
    f.pitch = (float)env->self.pitch;
    f.weapon_class = (float)env->self.weapon;
    f.weapon_range = (float)ws->range;

    rl_refresh_enemy_cache(env);

    int has_los = 0;
    const kn_rl_actor_t *enemy = rl_pick_enemy(env, &has_los);
    if (enemy && has_los) {
        double dx = enemy->x - env->self.x;
        double dy = enemy->y - env->self.y;
        double dz = enemy->z - env->self.z;
        double dist = hypot(dx, dz);
        double self_eye_y = env->self.y + (env->self.crouching ? KN_RL_CROUCH_EYE_HEIGHT : KN_RL_EYE_HEIGHT);
        double enemy_spd = hypot(enemy->vx, enemy->vz);
        double aim_frac = (enemy->on_ground && enemy_spd < 15.0) ? 0.86 : 0.78;
        double enemy_eye_y = enemy->y + KN_RL_PLAYER_HEIGHT * aim_frac;
        double yaw_to = atan2(-dx, -dz);
        double pitch_to = rl_clamp(atan2(enemy_eye_y - self_eye_y, dist > 1e-6 ? dist : 0.1),
                                   -KN_RL_MAX_PITCH, KN_RL_MAX_PITCH);

        f.has_enemy = 1;
        f.enemy_rel_pos[0] = (float)dx;
        f.enemy_rel_pos[1] = (float)dy;
        f.enemy_rel_pos[2] = (float)dz;
        f.enemy_rel_vel[0] = (float)(enemy->vx - env->self.vx);
        f.enemy_rel_vel[1] = (float)(enemy->vy - env->self.vy);
        f.enemy_rel_vel[2] = (float)(enemy->vz - env->self.vz);
        f.enemy_dist = (float)dist;
        f.enemy_los = 1;
        f.enemy_yaw_err = (float)rl_wrap_pi(yaw_to - env->self.yaw);
        f.enemy_pitch_err = (float)rl_wrap_pi(pitch_to - env->self.pitch);
        f.enemy_hp_ratio = (enemy->max_hp > 0.0) ? (float)(enemy->hp / enemy->max_hp) : 1.0f;
    } else {
        f.enemy_dist = 100.0f;
        f.enemy_hp_ratio = 1.0f;
    }

    /* 8 horizontal wall-probe rays matching kn_policy.c ray convention. */
    double sy = sin(env->self.yaw);
    double cy = cos(env->self.yaw);
    double fx = -sy, fz = -cy;
    double rx = cy, rz = -sy;
    const double d45 = 0.70710678118654752440;
    double dirs[8][3] = {
        {fx, 0.0, fz},
        {(fx + rx) * d45, 0.0, (fz + rz) * d45},
        {rx, 0.0, rz},
        {(rx - fx) * d45, 0.0, (rz - fz) * d45},
        {-fx, 0.0, -fz},
        {(-fx - rx) * d45, 0.0, (-fz - rz) * d45},
        {-rx, 0.0, -rz},
        {(fx - rx) * d45, 0.0, (fz - rz) * d45},
    };
    double orig[3] = {
        env->self.x,
        env->self.y + (env->self.crouching ? KN_RL_CROUCH_EYE_HEIGHT : KN_RL_EYE_HEIGHT),
        env->self.z,
    };
    if (env->map_loaded && env->self.alive) {
        for (int i = 0; i < 8; i++) {
            double d = kn_map_ray_distance(&env->map, orig, dirs[i], KN_RL_RAY_MAX_DIST);
            f.rays_8[i] = (float)rl_clamp(d / KN_RL_RAY_MAX_DIST, 0.0, 1.0);
        }
    } else {
        for (int i = 0; i < 8; i++) {
            f.rays_8[i] = 1.0f;
        }
    }

    f.bhop_chain = env->bhop_chain;
    float arc = f.rays_8[0];
    if (f.rays_8[1] < arc) arc = f.rays_8[1];
    if (f.rays_8[7] < arc) arc = f.rays_8[7];
    f.arc_clearance = arc;

    if (env->has_damaged_from) {
        double tyaw = atan2(-(env->last_damaged_from[0] - env->self.x),
                            -(env->last_damaged_from[2] - env->self.z));
        f.threat_yaw_err = (float)rl_wrap_pi(tyaw - env->self.yaw);
    }

    /* Goal points to active mode objective position. */
    double goal[3];
    rl_active_goal_pos(env, goal);
    double gdx = goal[0] - env->self.x;
    double gdz = goal[2] - env->self.z;
    double gdist = hypot(gdx, gdz);
    double gyaw = (gdist > 1e-3) ? atan2(-gdx, -gdz) : env->self.yaw;
    f.goal_dist = (float)gdist;
    f.goal_yaw_err = (float)rl_wrap_pi(gyaw - env->self.yaw);
    f.next_turn_angle = (float)rl_wrap_pi(gyaw - env->prev_goal_yaw);
    env->prev_goal_yaw = gyaw;

    f.stuck_ratio = (float)rl_clamp(env->stuck_s / KN_RL_STUCK_TRIGGER_S, 0.0, 1.0);
    if (f.ammo_ratio <= 0.0f || f.reload_active || (f.ammo_ratio <= 0.25f && !has_los)) {
        f.behavior_code = 0.85f;
    } else if (f.hp_ratio <= 0.35f) {
        f.behavior_code = 1.0f;
    } else if (has_los) {
        f.behavior_code = 0.5f;
    } else {
        f.behavior_code = 0.0f;
    }
    f.air_time = (float)env->air_time;
    f.strafe_phase = (float)env->strafe_phase;

    env->last_features = f;
    kn_policy_build_feature_vector(&f, obs_out);
    memcpy(env->last_obs, obs_out, sizeof(env->last_obs));
}

static void rl_move_actor_with_collision(const kn_rl_env_t *env, kn_rl_actor_t *a, double dt) {
    double nx = a->x + a->vx * dt;
    double nz = a->z + a->vz * dt;
    double min_x = env->map_center[0] - env->map_half_extents[0];
    double max_x = env->map_center[0] + env->map_half_extents[0];
    double min_z = env->map_center[2] - env->map_half_extents[2];
    double max_z = env->map_center[2] + env->map_half_extents[2];

    nx = rl_clamp(nx, min_x, max_x);
    nz = rl_clamp(nz, min_z, max_z);

    if (!rl_point_inside_solid(env, nx, a->y, nz, KN_RL_PLAYER_RADIUS)) {
        a->x = nx;
        a->z = nz;
    } else if (!rl_point_inside_solid(env, nx, a->y, a->z, KN_RL_PLAYER_RADIUS)) {
        a->x = nx;
        a->vz *= 0.2;
    } else if (!rl_point_inside_solid(env, a->x, a->y, nz, KN_RL_PLAYER_RADIUS)) {
        a->z = nz;
        a->vx *= 0.2;
    } else {
        a->vx *= 0.1;
        a->vz *= 0.1;
    }

    a->vy -= KN_RL_GRAVITY * dt;
    a->y += a->vy * dt;
    if (a->y <= env->floor_y) {
        a->y = env->floor_y;
        a->vy = 0.0;
        a->on_ground = 1;
    } else {
        a->on_ground = 0;
    }
}

static void rl_on_self_kill_mode_hook(kn_rl_env_t *env, const kn_rl_actor_t *victim,
                                      kn_rl_reward_terms_t *step_r) {
    env->team_score++;
    if (env->mode_id == 10) {
        /* Gun Game: advance weapon class on kill. */
        int next_w = (env->self.primary_weapon + 1) % 7;
        env->self.primary_weapon = next_w;
        env->self.primary_ammo = rl_effective_mag(env->mode_id, next_w);
        if (!env->self.using_secondary) {
            env->self.weapon = next_w;
            env->self.ammo = env->self.primary_ammo;
            env->self.max_ammo = env->self.primary_ammo;
            env->self.reload_timer_s = 0.0;
        }
        step_r->objective_progress += 1.0;
        env->stats.obj_completions++;
    } else if (env->mode_id == 17) {
        /* One in the Chamber: +1 bullet on kill. */
        env->self.ammo = 1;
        env->self.primary_ammo = 1;
        env->self.reload_timer_s = 0.0;
        step_r->objective_progress += 0.75;
    } else if (env->mode_id == 27) {
        /* Kranked FFA: speed surge on kill. */
        env->self.kranked_timer_s = 4.0;
        step_r->objective_progress += 0.5;
    }

    if (env->mode_category == KN_RL_MODE_CAT_SLAYER ||
        env->mode_category == KN_RL_MODE_CAT_TEAM_SLAYER) {
        step_r->objective_progress += 0.6;
        env->stats.obj_completions++;
    } else if (env->mode_category == KN_RL_MODE_CAT_DEPOSIT) {
        /* Drop dogtag/token pickup near victim or bank directly. */
        env->obj_tokens_held++;
        if (env->mode_id == 19) {
            /* Kill Confirmed: move pickup target to victim dogtag position. */
            env->obj_pos[0] = victim->x;
            env->obj_pos[1] = victim->y;
            env->obj_pos[2] = victim->z;
        }
        step_r->objective_progress += 0.4;
    } else if (env->mode_category == KN_RL_MODE_CAT_JUGGERNAUT && victim->max_hp > 150.0) {
        step_r->objective_progress += 3.0;
        env->stats.obj_completions++;
    }
}

static void rl_step_mode_objective(kn_rl_env_t *env, double dt, int interact_cmd,
                                   kn_rl_reward_terms_t *step_r) {
    double goal[3];
    rl_active_goal_pos(env, goal);
    double obj_dist = hypot(goal[0] - env->self.x, goal[2] - env->self.z);

    /* Check if any living enemy contests the objective zone. */
    int contested = 0;
    for (int i = 0; i < env->enemy_count; i++) {
        const kn_rl_actor_t *e = &env->enemies[i];
        if (!e->alive) continue;
        if (hypot(goal[0] - e->x, goal[2] - e->z) <= env->obj_radius) {
            contested = 1;
            break;
        }
    }
    env->obj_contested = contested;

    /* Sharp Shooter (mode 21): rotate weapon every 10s. */
    env->obj_mode_timer_s += dt;
    if (env->mode_id == 21 && env->obj_mode_timer_s >= 10.0) {
        env->obj_mode_timer_s = 0.0;
        int next_w = (env->self.primary_weapon + 1) % 7;
        env->self.primary_weapon = next_w;
        env->self.primary_ammo = rl_effective_mag(env->mode_id, next_w);
        if (!env->self.using_secondary) {
            env->self.weapon = next_w;
            env->self.ammo = env->self.primary_ammo;
            env->self.max_ammo = env->self.primary_ammo;
            env->self.reload_timer_s = 0.0;
        }
    }

    double interact_mult = interact_cmd ? 1.25 : 1.0;

    switch (env->mode_category) {
    case KN_RL_MODE_CAT_CTF: {
        if (!env->obj_carrying_flag) {
            if (obj_dist <= env->obj_radius) {
                env->obj_carrying_flag = 1;
                env->stats.reached_objective = 1;
                if (env->stats.time_to_first_objective_s < 0.0) {
                    env->stats.time_to_first_objective_s = (double)(env->step_count + 1) * dt;
                    step_r->time_to_objective += 0.5;
                }
                step_r->objective_progress += 1.0;
                rl_active_goal_pos(env, goal);
                obj_dist = hypot(goal[0] - env->self.x, goal[2] - env->self.z);
            }
        } else {
            /* Team Defender (28) / Carrier (30) score continuously while holding flag. */
            if (env->mode_id == 28 || env->mode_id == 30) {
                env->obj_capture_s += dt;
                step_r->objective_progress += 0.20;
            }
            if (obj_dist <= env->obj_radius) {
                env->obj_carrying_flag = 0;
                env->stats.obj_completions++;
                env->team_score += 5;
                step_r->objective_progress += 3.0;
                rl_sample_open_point(env, env->obj_pos);
                rl_active_goal_pos(env, goal);
                obj_dist = hypot(goal[0] - env->self.x, goal[2] - env->self.z);
            }
        }
        break;
    }
    case KN_RL_MODE_CAT_DOMINATION: {
        if (obj_dist <= env->obj_radius) {
            double rate = contested ? 0.45 : 1.0;
            env->obj_capture_s += dt * rate * interact_mult;
            env->stats.objective_capture_s += dt * rate;
            env->stats.objective_progress_frac =
                rl_clamp(env->obj_capture_s / env->obj_capture_target_s, 0.0, 1.0);
            step_r->objective_progress += contested ? 0.12 : 0.25;
            if (!env->stats.reached_objective) {
                env->stats.reached_objective = 1;
                env->stats.time_to_first_objective_s = (double)(env->step_count + 1) * dt;
                step_r->time_to_objective += 0.5;
            }
            if (env->obj_capture_s >= env->obj_capture_target_s) {
                env->dom_owner[env->dom_active_idx] = 1;
                env->dom_active_idx = (env->dom_active_idx + 1) % 3;
                env->obj_capture_s = 0.0;
                env->stats.obj_completions++;
                step_r->objective_progress += 2.2;
                rl_active_goal_pos(env, goal);
                obj_dist = hypot(goal[0] - env->self.x, goal[2] - env->self.z);
            }
        }
        /* Passive score for owned zones. */
        int owned = env->dom_owner[0] + env->dom_owner[1] + env->dom_owner[2];
        if (owned > 0) {
            step_r->objective_progress += 0.02 * (double)owned;
        }
        break;
    }
    case KN_RL_MODE_CAT_DEPOSIT: {
        if (obj_dist <= env->obj_radius) {
            if (!env->stats.reached_objective) {
                env->stats.reached_objective = 1;
                env->stats.time_to_first_objective_s = (double)(env->step_count + 1) * dt;
                step_r->time_to_objective += 0.5;
            }
            if (env->obj_tokens_held > 0) {
                double bank_bonus = 1.2 * (double)env->obj_tokens_held;
                step_r->objective_progress += bank_bonus;
                env->stats.obj_completions += (uint32_t)env->obj_tokens_held;
                env->team_score += env->obj_tokens_held;
                env->obj_tokens_held = 0;
                rl_sample_open_point(env, env->obj_pos);
                obj_dist = hypot(env->obj_pos[0] - env->self.x, env->obj_pos[2] - env->self.z);
            } else {
                env->obj_capture_s += dt * interact_mult;
                step_r->objective_progress += 0.12;
                if (env->obj_capture_s >= 3.0) {
                    env->obj_capture_s = 0.0;
                    env->obj_tokens_held++;
                    step_r->objective_progress += 0.5;
                }
            }
        }
        break;
    }
    case KN_RL_MODE_CAT_DEFUSE: {
        if (obj_dist <= env->obj_radius) {
            env->obj_capture_s += dt * interact_mult;
            env->stats.objective_capture_s += dt;
            env->stats.objective_progress_frac =
                rl_clamp(env->obj_capture_s / 4.0, 0.0, 1.0);
            step_r->objective_progress += 0.30;
            if (!env->stats.reached_objective) {
                env->stats.reached_objective = 1;
                env->stats.time_to_first_objective_s = (double)(env->step_count + 1) * dt;
                step_r->time_to_objective += 0.5;
            }
            if (env->obj_capture_s >= 4.0) {
                env->obj_bomb_planted = !env->obj_bomb_planted;
                env->obj_capture_s = 0.0;
                env->stats.obj_completions++;
                step_r->objective_progress += 2.5;
                rl_sample_open_point(env, env->obj_pos);
                obj_dist = hypot(env->obj_pos[0] - env->self.x, env->obj_pos[2] - env->self.z);
            }
        }
        break;
    }
    case KN_RL_MODE_CAT_RACE: {
        if (obj_dist <= env->obj_radius) {
            env->stats.obj_completions++;
            env->stats.objective_capture_s += dt;
            env->stats.objective_progress_frac =
                rl_clamp((double)env->stats.obj_completions / 6.0, 0.0, 1.0);
            step_r->objective_progress += 1.5;
            if (!env->stats.reached_objective) {
                env->stats.reached_objective = 1;
                env->stats.time_to_first_objective_s = (double)(env->step_count + 1) * dt;
                step_r->time_to_objective += 0.6;
            }
            rl_sample_open_point(env, env->obj_pos);
            obj_dist = hypot(env->obj_pos[0] - env->self.x, env->obj_pos[2] - env->self.z);
        }
        break;
    }
    case KN_RL_MODE_CAT_SURVIVAL:
    case KN_RL_MODE_CAT_INFECTED: {
        /* Reward surviving + holding safe zone. */
        step_r->objective_progress += 0.03;
        if (obj_dist <= env->obj_radius) {
            env->obj_capture_s += dt;
            env->stats.objective_capture_s = env->obj_capture_s;
            env->stats.objective_progress_frac =
                rl_clamp(env->obj_capture_s / env->obj_capture_target_s, 0.0, 1.0);
            step_r->objective_progress += 0.15;
            if (!env->stats.reached_objective) {
                env->stats.reached_objective = 1;
                env->stats.time_to_first_objective_s = (double)(env->step_count + 1) * dt;
                step_r->time_to_objective += 0.4;
            }
        }
        break;
    }
    default: {
        /* Hardpoint (2), King (16), Zone/Blitz/Simon/Trade (9,18,24), Slayer/TDM/Juggernaut. */
        if (obj_dist <= env->obj_radius) {
            double rate = contested ? 0.5 : 1.0;
            env->obj_capture_s += dt * rate;
            env->stats.objective_capture_s = env->obj_capture_s;
            env->stats.objective_progress_frac =
                rl_clamp(env->obj_capture_s / env->obj_capture_target_s, 0.0, 1.0);
            step_r->objective_progress += contested ? 0.15 : 0.25;
            if (!env->stats.reached_objective) {
                env->stats.reached_objective = 1;
                env->stats.time_to_first_objective_s = (double)(env->step_count + 1) * dt;
                step_r->time_to_objective += 0.5;
            }
            if (env->obj_capture_s >= env->obj_capture_target_s) {
                step_r->objective_progress += 2.0;
                env->stats.obj_completions++;
                env->obj_capture_s = 0.0;
                rl_sample_open_point(env, env->obj_pos);
                obj_dist = hypot(env->obj_pos[0] - env->self.x, env->obj_pos[2] - env->self.z);
            }
        }
        break;
    }
    }

    if (obj_dist > env->obj_radius) {
        double delta_d = env->prev_obj_dist - obj_dist;
        step_r->time_to_objective += rl_clamp(0.015 * delta_d, -0.15, 0.15);
        if (!env->stats.reached_objective) {
            step_r->time_to_objective -= 0.002;
        }
    }
    env->prev_obj_dist = obj_dist;
}

int kn_rl_env_init(kn_rl_env_t *env, const char *map_dir) {
    if (!env) return -1;
    memset(env, 0, sizeof(*env));
    const char *dir = (map_dir && map_dir[0] != '\0') ? map_dir : getenv("KN_MAP_DIR");
    if (!dir || dir[0] == '\0') dir = KN_RL_DEFAULT_MAP_DIR;
    snprintf(env->map_dir, sizeof(env->map_dir), "%s", dir);
    env->loaded_map_index = -1;
    env->dt_s = 0.05;
    env->max_steps = KN_RL_DEFAULT_MAX_STEPS;
    env->mode_id = 2; /* Hardpoint default */
    env->mode_category = kn_rl_mode_category(env->mode_id);
    env->obj_radius = 26.0;
    env->obj_capture_target_s = 10.0;
    return 0;
}

void kn_rl_env_destroy(kn_rl_env_t *env) {
    if (!env) return;
    rl_col_grid_free(&env->col_grid);
    if (env->map_loaded) {
        kn_map_free(&env->map);
        env->map_loaded = 0;
    }
    env->loaded_map_index = -1;
}

int kn_rl_env_set_mode(kn_rl_env_t *env, int mode_id) {
    if (!env || mode_id < 0 || mode_id >= KN_RL_NUM_MODES) return -1;
    env->mode_id = mode_id;
    env->mode_category = kn_rl_mode_category(mode_id);
    return 0;
}

int kn_rl_env_reset_mode(kn_rl_env_t *env, uint64_t seed, int map_index, int mode_id,
                         float obs_out[KN_RL_OBS_DIM]) {
    if (!env || !obs_out) return -1;
    if (mode_id < 0 || mode_id >= KN_RL_NUM_MODES) mode_id = 2;
    env->mode_id = mode_id;
    env->mode_category = kn_rl_mode_category(mode_id);
    return kn_rl_env_reset(env, seed, map_index, obs_out);
}

int kn_rl_env_reset(kn_rl_env_t *env, uint64_t seed, int map_index, float obs_out[KN_RL_OBS_DIM]) {
    if (!env || !obs_out) return -1;
    if (map_index < 0) map_index = 0;
    if (env->mode_id < 0 || env->mode_id >= KN_RL_NUM_MODES) env->mode_id = 2;
    env->mode_category = kn_rl_mode_category(env->mode_id);

    if (!env->map_loaded || env->loaded_map_index != map_index) {
        if (env->map_loaded) {
            kn_map_free(&env->map);
            env->map_loaded = 0;
            env->loaded_map_index = -1;
        }
        char path[768];
        if (rl_find_map_path(env->map_dir, map_index, path, sizeof(path)) == 0) {
            if (kn_map_load(path, &env->map) == 0) {
                env->map_loaded = 1;
                env->loaded_map_index = map_index;
            }
        }
        rl_compute_map_bounds(env);
    }

    env->seed = seed;
    rl_rng_seed(&env->rng_state,
                seed ^ ((uint64_t)(map_index + 1) * 0x9E3779B97F4A7C15ULL) ^
                    ((uint64_t)(env->mode_id + 1) * 0xBF58476D1CE4E5B9ULL));
    env->step_count = 0;
    env->done = 0;
    env->team_score = 0;
    env->enemy_team_score = 0;
    env->air_time = 0.0;
    env->ground_time = 0.0;
    env->prev_on_ground = 1;
    env->bhop_chain = 0.0f;
    env->strafe_phase = 0.0;
    env->stuck_s = 0.0;
    env->stuck_window_s = 0.0;
    env->has_damaged_from = 0;
    env->damage_memory_s = 0.0;
    env->speed_accum = 0.0;
    env->obj_capture_s = 0.0;
    env->obj_carrying_flag = 0;
    env->obj_tokens_held = 0;
    env->obj_contested = 0;
    env->obj_bomb_planted = 0;
    env->obj_mode_timer_s = 0.0;
    env->dom_owner[0] = 0;
    env->dom_owner[1] = 0;
    env->dom_owner[2] = 0;
    env->dom_active_idx = 0;

    memset(&env->reward_terms, 0, sizeof(env->reward_terms));
    memset(&env->stats, 0, sizeof(env->stats));
    memset(env->visited_grid, 0, sizeof(env->visited_grid));
    env->prev_stuck_active = 0;
    env->prev_enemy_los = 0;
    env->time_since_contact_s = 0.0;
    env->prev_move_dir[0] = 0.0;
    env->prev_move_dir[1] = 0.0;
    env->aim_err_rad_accum = 0.0;
    env->prev_aim_err_rad = KN_RL_PI;

    env->stats.map_index = map_index;
    env->stats.map_boxes = env->map_loaded ? env->map.count : 0;
    env->stats.mode_id = env->mode_id;
    env->stats.navigable_cells = (env->navigable_cell_count > 0) ? env->navigable_cell_count : KN_RL_GRID_CELLS;
    env->stats.time_to_first_objective_s = -1.0;
    env->stats.time_to_first_contact_s = -1.0;
    env->stats.time_to_first_shot_s = -1.0;
    env->stats.aim_convergence_rad = KN_RL_PI;

    rl_sample_open_point(env, env->obj_pos);
    rl_sample_open_point(env, env->obj_secondary_pos);
    for (int z = 0; z < 3; z++) {
        rl_sample_open_point(env, env->dom_zones[z]);
    }
    rl_init_actor(env, &env->self, 1, rl_rng_range(&env->rng_state, -KN_RL_PI, KN_RL_PI), 0);
    env->prev_self_pos[0] = env->self.x;
    env->prev_self_pos[1] = env->self.y;
    env->prev_self_pos[2] = env->self.z;
    int start_cell = rl_pos_to_grid_cell(env, env->self.x, env->self.z);
    env->visited_grid[start_cell] = 1;
    env->stats.visited_cells = 1;
    env->stats.map_coverage_pct =
        100.0 * (double)env->stats.visited_cells / (double)env->stats.navigable_cells;

    double goal[3];
    rl_active_goal_pos(env, goal);
    env->prev_obj_dist = hypot(goal[0] - env->self.x, goal[2] - env->self.z);
    env->prev_goal_yaw = atan2(-(goal[0] - env->self.x), -(goal[2] - env->self.z));
    env->stuck_anchor[0] = env->self.x;
    env->stuck_anchor[1] = env->self.y;
    env->stuck_anchor[2] = env->self.z;

    env->enemy_count = (env->mode_category == KN_RL_MODE_CAT_INFECTED) ? 4 : 3;
    for (int i = 0; i < env->enemy_count; i++) {
        int is_boss = (env->mode_category == KN_RL_MODE_CAT_JUGGERNAUT && i == 0) ? 1 : 0;
        rl_init_actor(env, &env->enemies[i], 2 + i,
                      rl_rng_range(&env->rng_state, -KN_RL_PI, KN_RL_PI), is_boss);
    }

    env->enemy_cache_valid = 0;
    rl_build_observation(env, obs_out);
    return 0;
}

int kn_rl_env_step(kn_rl_env_t *env, const float action[KN_RL_ACT_DIM],
                   float obs_out[KN_RL_OBS_DIM], float *reward_out, int *done_out) {
    if (!env || !action || !obs_out || !reward_out || !done_out) return -1;
    if (env->done) {
        memcpy(obs_out, env->last_obs, sizeof(env->last_obs));
        *reward_out = 0.0f;
        *done_out = 1;
        return 0;
    }

    double dt = env->dt_s;
    kn_rl_reward_terms_t step_r;
    memset(&step_r, 0, sizeof(step_r));

    /* Decode all 14 KRBOT1 action logits identically to kr_bot_core::decode_action
     * plus weapon/ADS/melee/interact/ability channels (9..13). */
    double move_z = (double)rl_safe_tanh(action[0]);
    double move_x = (double)rl_safe_tanh(action[1]);
    int jump_cmd = (rl_safe_sigmoid(action[2]) > 0.5f) ? 1 : 0;
    int crouch_cmd = (rl_safe_sigmoid(action[3]) > 0.5f) ? 1 : 0;
    int fire_cmd = (rl_safe_sigmoid(action[4]) > 0.5f) ? 1 : 0;
    double yaw_delta = (double)rl_safe_tanh(action[5]);
    double pitch_delta = (double)rl_safe_tanh(action[6]);
    int reload_cmd = (rl_safe_sigmoid(action[7]) > 0.5f) ? 1 : 0;
    double strafe_cmd = (double)rl_safe_tanh(action[8]);
    int ads_cmd = (rl_safe_sigmoid(action[9]) > 0.5f) ? 1 : 0;
    int switch_cmd = (rl_safe_sigmoid(action[10]) > 0.5f) ? 1 : 0;
    int melee_cmd = (rl_safe_sigmoid(action[11]) > 0.5f) ? 1 : 0;
    int interact_cmd = (rl_safe_sigmoid(action[12]) > 0.5f) ? 1 : 0;
    int ability_cmd = (rl_safe_sigmoid(action[13]) > 0.5f) ? 1 : 0;
    double step_wish_len = 0.0;

    /* 1. Self respawn handling. */
    if (!env->self.alive) {
        env->self.respawn_timer_s -= dt;
        if (env->self.respawn_timer_s <= 0.0) {
            rl_init_actor(env, &env->self, 1, env->self.yaw, 0);
            env->obj_carrying_flag = 0;
            env->obj_tokens_held = 0;
            double goal[3];
            rl_active_goal_pos(env, goal);
            env->prev_obj_dist = hypot(goal[0] - env->self.x, goal[2] - env->self.z);
        }
    } else {
        /* Decrement timers. */
        if (env->self.switch_cooldown_s > 0.0) {
            env->self.switch_cooldown_s -= dt;
            if (env->self.switch_cooldown_s < 0.0) env->self.switch_cooldown_s = 0.0;
        }
        if (env->self.melee_cooldown_s > 0.0) {
            env->self.melee_cooldown_s -= dt;
            if (env->self.melee_cooldown_s < 0.0) env->self.melee_cooldown_s = 0.0;
        }
        if (env->self.kranked_timer_s > 0.0) {
            env->self.kranked_timer_s -= dt;
            if (env->self.kranked_timer_s < 0.0) env->self.kranked_timer_s = 0.0;
        }

        /* Weapon switch between primary and secondary. */
        if (switch_cmd && env->self.switch_cooldown_s <= 0.0) {
            if (env->self.using_secondary) {
                env->self.secondary_ammo = env->self.ammo;
                env->self.using_secondary = 0;
                env->self.weapon = env->self.primary_weapon;
                env->self.ammo = env->self.primary_ammo;
                env->self.max_ammo = rl_effective_mag(env->mode_id, env->self.weapon);
            } else {
                env->self.primary_ammo = env->self.ammo;
                env->self.using_secondary = 1;
                env->self.weapon = env->self.secondary_weapon;
                env->self.ammo = env->self.secondary_ammo;
                env->self.max_ammo = rl_effective_mag(env->mode_id, env->self.weapon);
            }
            env->self.reload_timer_s = 0.0;
            env->self.switch_cooldown_s = KN_RL_SWITCH_COOLDOWN_S;
        }

        const kn_rl_weapon_spec_t *ws = rl_weapon_spec(env->self.weapon);
        env->self.ads_active = (ads_cmd && env->self.reload_timer_s <= 0.0) ? 1 : 0;

        /* 2. Aim integration (matches kn_policy.c FLICK_YAW_MULT). */
        double yaw_mult = (fabs(yaw_delta) > 0.75) ? 1.45 : 1.0;
        double ads_sens = env->self.ads_active ? 0.78 : 1.0;
        env->self.yaw = rl_wrap_pi(env->self.yaw + yaw_delta * KN_RL_AIM_YAW_RATE * yaw_mult * ads_sens * dt);
        env->self.pitch = rl_clamp(env->self.pitch + pitch_delta * KN_RL_AIM_PITCH_RATE * ads_sens * dt,
                                   -KN_RL_MAX_PITCH, KN_RL_MAX_PITCH);

        /* 3. Movement, bhop, crouch, and slide physics. */
        double sy = sin(env->self.yaw);
        double cy = cos(env->self.yaw);
        double fx = -sy, fz = -cy;
        double rx = cy, rz = -sy;
        double lat_x = rl_clamp(move_x + 0.25 * strafe_cmd, -1.0, 1.0);
        double wish_x = fx * move_z + rx * lat_x;
        double wish_z = fz * move_z + rz * lat_x;
        double wish_len = hypot(wish_x, wish_z);
        if (wish_len > 1.0) {
            wish_x /= wish_len;
            wish_z /= wish_len;
            wish_len = 1.0;
        }
        step_wish_len = wish_len;

        double hspd = hypot(env->self.vx, env->self.vz);
        env->self.crouching = crouch_cmd;

        if (env->self.slide_timer > 0.0) {
            env->self.slide_timer -= dt;
            if (env->self.slide_timer < 0.0) env->self.slide_timer = 0.0;
        }

        double spd_mult = ws->move_mult;
        if (env->self.kranked_timer_s > 0.0) spd_mult *= 1.25;
        if (env->mode_id == 36 && ability_cmd) spd_mult *= 1.20; /* Impulsed */
        if (env->self.ads_active && env->self.slide_timer <= 0.0) spd_mult *= 0.80;
        if (env->self.crouching && env->self.slide_timer <= 0.0) spd_mult *= 0.72;

        if (env->self.on_ground) {
            if (crouch_cmd && env->self.can_slide && hspd > 26.0 && env->self.slide_timer <= 0.0) {
                env->self.slide_timer = KN_RL_SLIDE_DURATION;
                env->self.can_slide = 0;
                double dir_x = env->self.vx / (hspd > 1e-6 ? hspd : 1.0);
                double dir_z = env->self.vz / (hspd > 1e-6 ? hspd : 1.0);
                double new_spd = hspd + KN_RL_SLIDE_BOOST;
                if (new_spd > KN_RL_MAX_SLIDE_SPD) new_spd = KN_RL_MAX_SLIDE_SPD;
                env->self.vx = dir_x * new_spd;
                env->self.vz = dir_z * new_spd;
            } else {
                double fric = env->self.slide_timer > 0.0 ? 2.5 : KN_RL_GROUND_FRICTION;
                double drop = 1.0 - fric * dt;
                if (drop < 0.0) drop = 0.0;
                env->self.vx *= drop;
                env->self.vz *= drop;
                env->self.vx += wish_x * KN_RL_GROUND_ACCEL * dt;
                env->self.vz += wish_z * KN_RL_GROUND_ACCEL * dt;
                double max_s = (env->self.slide_timer > 0.0)
                                   ? KN_RL_MAX_SLIDE_SPD
                                   : (KN_RL_GROUND_MAX_SPD * spd_mult);
                double cur_s = hypot(env->self.vx, env->self.vz);
                if (cur_s > max_s) {
                    env->self.vx *= max_s / cur_s;
                    env->self.vz *= max_s / cur_s;
                }
            }
            if (jump_cmd) {
                env->self.vy = KN_RL_JUMP_VY;
                env->self.on_ground = 0;
                env->self.can_slide = 1;
                env->self.slide_timer = 0.0;
                if (env->ground_time <= 0.25 && hspd > 30.0) {
                    env->bhop_chain += 1.0f;
                    if (env->bhop_chain > 20.0f) env->bhop_chain = 20.0f;
                    if ((double)env->bhop_chain > env->stats.max_bhop_chain) {
                        env->stats.max_bhop_chain = (double)env->bhop_chain;
                    }
                    step_r.movement_efficiency += 0.02;
                    step_r.bhop_speed += 0.12 + 0.03 * (double)env->bhop_chain;
                }
            }
        } else {
            env->self.vx += wish_x * KN_RL_AIR_ACCEL * dt;
            env->self.vz += wish_z * KN_RL_AIR_ACCEL * dt;
            double cur_s = hypot(env->self.vx, env->self.vz);
            if (cur_s > KN_RL_MAX_SLIDE_SPD) {
                env->self.vx *= KN_RL_MAX_SLIDE_SPD / cur_s;
                env->self.vz *= KN_RL_MAX_SLIDE_SPD / cur_s;
            }
        }

        rl_move_actor_with_collision(env, &env->self, dt);

        if (env->self.on_ground) {
            env->air_time = 0.0;
            env->ground_time += dt;
            if (env->ground_time > 0.25) env->bhop_chain = 0.0f;
        } else {
            env->ground_time = 0.0;
            env->air_time += dt;
            if (env->air_time > 3.0) env->air_time = 3.0;
        }
        env->prev_on_ground = env->self.on_ground;

        /* Stuck detection (0.60s window matching kn_policy.c). */
        env->stuck_window_s += dt;
        if (env->stuck_window_s >= 0.60) {
            double moved = hypot(env->self.x - env->stuck_anchor[0],
                                 env->self.z - env->stuck_anchor[2]);
            if (moved < 1.5) {
                env->stuck_s += env->stuck_window_s;
                if (env->stuck_s > KN_RL_STUCK_TRIGGER_S * 2.0) {
                    env->stuck_s = KN_RL_STUCK_TRIGGER_S * 2.0;
                }
            } else {
                env->stuck_s -= env->stuck_window_s * 2.0;
                if (env->stuck_s < 0.0) env->stuck_s = 0.0;
            }
            env->stuck_anchor[0] = env->self.x;
            env->stuck_anchor[1] = env->self.y;
            env->stuck_anchor[2] = env->self.z;
            env->stuck_window_s = 0.0;
        }

        /* 4. Weapon reload, firing, ADS spread, and melee. */
        if (env->self.fire_cooldown_s > 0.0) {
            env->self.fire_cooldown_s -= dt;
            if (env->self.fire_cooldown_s < 0.0) env->self.fire_cooldown_s = 0.0;
        }
        if (env->self.reload_timer_s > 0.0) {
            env->self.reload_timer_s -= dt;
            if (env->self.reload_timer_s <= 0.0) {
                env->self.reload_timer_s = 0.0;
                env->self.ammo = env->self.max_ammo;
            }
        } else if ((reload_cmd || env->self.ammo <= 0) && env->self.ammo < env->self.max_ammo) {
            env->self.reload_timer_s = ws->reload_time_s;
        }

        /* Close-range melee attack (action[11]). */
        if (melee_cmd && env->self.melee_cooldown_s <= 0.0) {
            env->self.melee_cooldown_s = KN_RL_MELEE_COOLDOWN_S;
            for (int i = 0; i < env->enemy_count; i++) {
                kn_rl_actor_t *e = &env->enemies[i];
                if (!e->alive) continue;
                double dist = hypot(e->x - env->self.x, e->z - env->self.z);
                if (dist <= KN_RL_MELEE_RANGE) {
                    double dmg = (KN_RL_MELEE_DAMAGE > e->hp) ? e->hp : KN_RL_MELEE_DAMAGE;
                    e->hp -= dmg;
                    env->stats.damage_dealt += dmg;
                    step_r.damage_dealt += 0.03 * dmg;
                    if (e->hp <= 0.0) {
                        e->alive = 0;
                        e->respawn_timer_s = 2.0;
                        env->stats.kills++;
                        step_r.kills += 5.0;
                        if (hypot(env->self.vx, env->self.vz) > 35.0) {
                            step_r.combat_while_moving += 2.50;
                        }
                        rl_on_self_kill_mode_hook(env, e, &step_r);
                    }
                    break;
                }
            }
        }

        if (fire_cmd && env->self.reload_timer_s <= 0.0 && env->self.fire_cooldown_s <= 0.0 &&
            env->self.switch_cooldown_s <= 0.0 && env->self.ammo > 0) {
            env->self.ammo--;
            env->self.fire_cooldown_s = ws->fire_interval_s;
            env->stats.shots_fired++;

            if (!env->stats.had_first_shot) {
                env->stats.had_first_shot = 1;
                double t_now = (double)(env->step_count + 1) * dt;
                env->stats.time_to_first_shot_s = t_now;
                step_r.time_to_first_shot_s += 0.30 * rl_clamp(1.0 - (t_now / 10.0), 0.0, 1.0);
                if (env->stats.had_first_contact) {
                    double reaction_s = t_now - env->stats.time_to_first_contact_s;
                    if (reaction_s < 0.0) reaction_s = 0.0;
                    if (reaction_s > 0.5) {
                        step_r.first_shot_latency -= 0.12 * rl_clamp(reaction_s - 0.5, 0.0, 5.0);
                    }
                }
            }

            double self_eye[3] = {
                env->self.x,
                env->self.y + (env->self.crouching ? KN_RL_CROUCH_EYE_HEIGHT : KN_RL_EYE_HEIGHT),
                env->self.z,
            };

            /* Spread depends on ADS, crouch, and airborne state. */
            double spread = env->self.ads_active ? ws->ads_spread_rad : ws->hip_spread_rad;
            if (!env->self.on_ground) spread *= 1.45;
            else if (env->self.crouching) spread *= 0.85;
            double spread_y = (rl_rng_f64(&env->rng_state) - 0.5) * 2.0 * spread;
            double spread_p = (rl_rng_f64(&env->rng_state) - 0.5) * 2.0 * spread;
            double shot_yaw = rl_wrap_pi(env->self.yaw + spread_y);
            double shot_pitch = rl_clamp(env->self.pitch + spread_p, -KN_RL_MAX_PITCH, KN_RL_MAX_PITCH);

            int hit_idx = -1;
            double best_hit_d = ws->range;
            int is_headshot = 0;
            double head_mult = (env->mode_id == 34) ? 1.50 : 1.0; /* Bighead FFA */
            if (env->self.ads_active) head_mult *= 1.15;

            for (int i = 0; i < env->enemy_count; i++) {
                kn_rl_actor_t *e = &env->enemies[i];
                if (!e->alive) continue;
                double dx = e->x - env->self.x;
                double dz = e->z - env->self.z;
                double dist = hypot(dx, dz);
                if (dist > best_hit_d || dist < 1e-3) continue;

                double enemy_eye[3] = {e->x, e->y + KN_RL_PLAYER_HEIGHT * 0.78, e->z};
                if (env->enemy_cache_valid && dist <= 95.0) {
                    if (!env->enemy_los_cache[i]) continue;
                } else if (env->map_loaded && kn_map_segment_blocked(&env->map, self_eye, enemy_eye)) {
                    continue;
                }
                double yaw_to = atan2(-dx, -dz);
                double pitch_to = rl_clamp(atan2(enemy_eye[1] - self_eye[1], dist),
                                           -KN_RL_MAX_PITCH, KN_RL_MAX_PITCH);
                double yerr = fabs(rl_wrap_pi(yaw_to - shot_yaw));
                double perr = fabs(rl_wrap_pi(pitch_to - shot_pitch));
                double hit_ang = atan2(5.5, dist) + (env->self.ads_active ? 0.045 : 0.032);
                if (yerr <= hit_ang && perr <= hit_ang * 1.4) {
                    hit_idx = i;
                    best_hit_d = dist;
                    double hs_ang = hit_ang * 0.45 * head_mult;
                    is_headshot = (yerr <= hs_ang && perr <= hs_ang) ? 1 : 0;
                }
            }

            if (hit_idx >= 0) {
                kn_rl_actor_t *e = &env->enemies[hit_idx];
                double dmg = is_headshot ? ws->headshot_damage : ws->body_damage;
                if (env->mode_id == 17) dmg = 100.0; /* One in the Chamber */
                if (dmg > e->hp) dmg = e->hp;
                e->hp -= dmg;
                env->stats.shots_hit++;
                if (is_headshot) env->stats.headshots++;
                env->stats.damage_dealt += dmg;
                step_r.damage_dealt += 0.03 * dmg;
                step_r.accuracy += is_headshot ? 0.11 : 0.08;
                double ep_acc = (double)env->stats.shots_hit / (double)env->stats.shots_fired;
                step_r.shot_accuracy += (is_headshot ? 0.12 : 0.10) * ep_acc;
                step_r.hit_rate += is_headshot ? 0.14 : 0.10;
                double shot_hspd = hypot(env->self.vx, env->self.vz);
                if (shot_hspd > 35.0) {
                    step_r.combat_while_moving += is_headshot ? 0.45 : 0.30;
                }
                if (e->hp <= 0.0) {
                    e->alive = 0;
                    e->respawn_timer_s = 2.0;
                    env->stats.kills++;
                    step_r.kills += 5.0;
                    if (shot_hspd > 35.0) {
                        step_r.combat_while_moving += 2.50;
                    }
                    rl_on_self_kill_mode_hook(env, e, &step_r);
                }
            } else {
                double ep_acc = (double)env->stats.shots_hit / (double)env->stats.shots_fired;
                step_r.accuracy -= 0.015;
                step_r.shot_accuracy -= 0.025 * (1.0 - ep_acc);
                step_r.hit_rate -= 0.020;
            }

            /* shot_volume: reward active firing rate in LOS (shots fired per alive second). */
            if (env->last_features.enemy_los || hit_idx >= 0) {
                double alive_s = (double)(env->stats.alive_ticks + 1) * dt;
                double fire_rate_hz =
                    (double)env->stats.shots_fired / (alive_s > 0.25 ? alive_s : 0.25);
                step_r.shot_volume += 0.08 + 0.05 * rl_clamp(fire_rate_hz / 1.5, 0.0, 1.5);
            }
        }

        /* 5. Survival, speed, movement efficiency, behavior metrics, and mode objective. */
        double cur_hspd = hypot(env->self.vx, env->self.vz);
        env->speed_accum += cur_hspd;
        if (cur_hspd > env->stats.top_speed) env->stats.top_speed = cur_hspd;

        env->stats.alive_ticks++;
        if (cur_hspd > 8.0) {
            env->stats.moving_ticks++;
        } else if (cur_hspd <= 3.0) {
            env->stats.stationary_alive_ticks++;
        }

        /* alive_and_engaged: penalize idle-in-spawn, reward active engagement. */
        if (cur_hspd <= 3.0 && !fire_cmd) {
            step_r.alive_and_engaged -= 0.015;
        } else {
            step_r.alive_and_engaged += 0.008;
        }

        /* Sustained slidehop speed reward (45..120 u/s) and standing-still penalty (< 5 u/s). */
        if (cur_hspd > 45.0) {
            double spd_frac = rl_clamp((cur_hspd - 45.0) / 75.0, 0.0, 1.0);
            step_r.bhop_speed += 0.035 + 0.065 * spd_frac;
            if (env->bhop_chain >= 1.0f) {
                step_r.bhop_speed += 0.015 * rl_clamp((double)env->bhop_chain, 1.0, 10.0) / 10.0;
            }
        } else if (cur_hspd < 5.0) {
            step_r.bhop_speed -= 0.045;
        }

        /* movement_efficiency: reward genuine forward navigation progress toward goals/new cells;
         * penalize only actual non-combat oscillation or standing still. Stuck penalties are
         * tracked in stuck_penalty so they do not poison movement_efficiency. */
        double move_dx = env->self.x - env->prev_self_pos[0];
        double move_dz = env->self.z - env->prev_self_pos[2];
        double move_len = hypot(move_dx, move_dz);
        double goal_now[3];
        rl_active_goal_pos(env, goal_now);
        double goal_dist_now = hypot(goal_now[0] - env->self.x, goal_now[2] - env->self.z);
        double goal_progress = env->prev_obj_dist - goal_dist_now;
        double osc_pen = 0.0;
        if (move_len > 0.05) {
            double ndx = move_dx / move_len;
            double ndz = move_dz / move_len;
            double prev_len = hypot(env->prev_move_dir[0], env->prev_move_dir[1]);
            if (prev_len > 0.5 && !env->last_features.enemy_los) {
                double dot = ndx * env->prev_move_dir[0] + ndz * env->prev_move_dir[1];
                if (dot < -0.65) osc_pen = 0.006;
            }
            env->prev_move_dir[0] = ndx;
            env->prev_move_dir[1] = ndz;
        } else if (!fire_cmd && !env->last_features.enemy_los) {
            osc_pen = 0.004;
        }
        env->prev_self_pos[0] = env->self.x;
        env->prev_self_pos[1] = env->self.y;
        env->prev_self_pos[2] = env->self.z;

        /* Stuck transition counter + explicit stuck_penalty. */
        int stuck_now = (env->stuck_s >= KN_RL_STUCK_TRIGGER_S) ? 1 : 0;
        if (stuck_now && !env->prev_stuck_active) {
            env->stats.stuck_events++;
            step_r.stuck_penalty -= 0.25;
        }
        env->prev_stuck_active = stuck_now;

        double stuck_ratio = rl_clamp(env->stuck_s / KN_RL_STUCK_TRIGGER_S, 0.0, 1.0);
        if (stuck_ratio > 0.0) {
            step_r.stuck_penalty -= 0.015 * stuck_ratio;
        }

        /* map_coverage: reward entering newly visited navigable map cells. */
        int cell = rl_pos_to_grid_cell(env, env->self.x, env->self.z);
        if (!env->visited_grid[cell]) {
            env->visited_grid[cell] = 1;
            env->stats.visited_cells++;
            step_r.map_coverage += 0.30;
            step_r.movement_efficiency += 0.04;
            if (cur_hspd > 40.0) {
                step_r.bhop_speed += 0.10;
            }
        }

        /* Wall-grinding penalty: pushing movement input while barely translating. */
        if (step_wish_len > 0.3 && move_len < 0.35) {
            step_r.stuck_penalty -= 0.04;
        }

        step_r.survival += 0.005;
        double nav_spd_r = (cur_hspd > 8.0 && move_len > 0.05)
                               ? (0.012 * rl_clamp(cur_hspd / 46.0, 0.0, 1.5))
                               : 0.0;
        double goal_prog_r = (goal_progress > 0.0 && move_len > 0.05)
                                 ? (0.010 * rl_clamp(goal_progress, 0.0, 3.0))
                                 : 0.0;
        step_r.movement_efficiency += nav_spd_r + goal_prog_r - osc_pen;

        rl_step_mode_objective(env, dt, interact_cmd, &step_r);
    }

    /* 6. Scripted enemies update & combat. */
    env->enemy_cache_valid = 0;
    double enemy_goal[3];
    rl_active_goal_pos(env, enemy_goal);
    double enemy_spd_scale = (env->mode_category == KN_RL_MODE_CAT_INFECTED) ? 1.20 : 1.0;

    for (int i = 0; i < env->enemy_count; i++) {
        kn_rl_actor_t *e = &env->enemies[i];
        if (!e->alive) {
            e->respawn_timer_s -= dt;
            if (e->respawn_timer_s <= 0.0) {
                int is_boss = (env->mode_category == KN_RL_MODE_CAT_JUGGERNAUT && i == 0) ? 1 : 0;
                rl_init_actor(env, e, 2 + i, rl_rng_range(&env->rng_state, -KN_RL_PI, KN_RL_PI), is_boss);
            }
            continue;
        }
        e->strafe_timer_s -= dt;
        if (e->strafe_timer_s <= 0.0) {
            e->strafe_dir = -e->strafe_dir;
            e->strafe_timer_s = rl_rng_range(&env->rng_state, 0.5, 1.6);
        }

        double tx = enemy_goal[0];
        double tz = enemy_goal[2];
        int sees_self = 0;
        if (env->self.alive) {
            double dself = hypot(env->self.x - e->x, env->self.z - e->z);
            if (dself <= 95.0) {
                double e_eye[3] = {e->x, e->y + KN_RL_EYE_HEIGHT, e->z};
                double s_eye[3] = {env->self.x, env->self.y + KN_RL_PLAYER_HEIGHT * 0.78, env->self.z};
                if (!env->map_loaded || !kn_map_segment_blocked(&env->map, e_eye, s_eye)) {
                    sees_self = 1;
                    tx = env->self.x;
                    tz = env->self.z;
                }
            }
        }

        double dx = tx - e->x;
        double dz = tz - e->z;
        double d = hypot(dx, dz);
        e->yaw = atan2(-dx, -dz);
        double fx = -sin(e->yaw), fz = -cos(e->yaw);
        double rx = cos(e->yaw), rz = -sin(e->yaw);
        double fwd = (d > 22.0) ? 1.0 : ((d < 12.0) ? -0.4 : 0.1);
        double spd = (sees_self ? 28.0 : 32.0) * enemy_spd_scale;
        e->vx = (fx * fwd + rx * e->strafe_dir * 0.65) * spd;
        e->vz = (fz * fwd + rz * e->strafe_dir * 0.65) * spd;
        rl_move_actor_with_collision(env, e, dt);

        if (e->fire_cooldown_s > 0.0) e->fire_cooldown_s -= dt;
        if (sees_self && env->self.alive && e->fire_cooldown_s <= 0.0) {
            e->fire_cooldown_s = 0.28;
            double dself = hypot(env->self.x - e->x, env->self.z - e->z);
            double self_spd = hypot(env->self.vx, env->self.vz);
            double hit_prob = rl_clamp(0.42 - 0.0025 * dself - 0.002 * self_spd, 0.06, 0.45);
            if (rl_rng_f64(&env->rng_state) < hit_prob) {
                double dmg = (e->max_hp > 150.0) ? 20.0 : 14.0;
                if (dmg > env->self.hp) dmg = env->self.hp;
                env->self.hp -= dmg;
                env->stats.damage_taken += dmg;
                step_r.damage_taken -= 0.02 * dmg;
                env->last_damaged_from[0] = e->x;
                env->last_damaged_from[1] = e->y;
                env->last_damaged_from[2] = e->z;
                env->has_damaged_from = 1;
                env->damage_memory_s = KN_RL_DAMAGE_MEMORY_S;
                if (env->self.hp <= 0.0) {
                    env->self.alive = 0;
                    env->self.respawn_timer_s = 1.5;
                    env->stats.deaths++;
                    env->enemy_team_score++;
                    step_r.deaths -= 3.0;
                }
            }
        }
    }

    if (env->damage_memory_s > 0.0) {
        env->damage_memory_s -= dt;
        if (env->damage_memory_s <= 0.0) {
            env->damage_memory_s = 0.0;
            env->has_damaged_from = 0;
        }
    }

    env->strafe_phase = fmod(env->strafe_phase + dt * KN_RL_STRAFE_PHASE_RATE, KN_RL_TWO_PI);
    if (env->strafe_phase < 0.0) env->strafe_phase += KN_RL_TWO_PI;

    /* 7. Build next observation, corner_clearing, time_to_contact, and positioning aux. */
    rl_build_observation(env, obs_out);
    if (env->self.alive) {
        double arc_clear = (double)env->last_features.arc_clearance;
        double fwd_ray = (double)env->last_features.rays_8[0];
        double cur_hspd_post = hypot(env->self.vx, env->self.vz);
        step_r.positioning_aux += 0.01 * arc_clear;

        int has_los_now = env->last_features.enemy_los ? 1 : 0;
        if (has_los_now) {
            double yerr_abs = fabs((double)env->last_features.enemy_yaw_err);
            double perr_abs = fabs((double)env->last_features.enemy_pitch_err);
            double ang_err_rad = hypot(yerr_abs, perr_abs);
            env->aim_err_rad_accum += ang_err_rad;
            env->stats.visible_enemy_ticks++;
            step_r.aim_convergence += 0.03 * exp(-ang_err_rad * 4.0);
            if (yerr_abs < 0.12 && perr_abs < 0.15) {
                env->stats.aim_lock_ticks++;
                if (cur_hspd_post > 35.0) {
                    double spd_bonus = rl_clamp((cur_hspd_post - 35.0) / 60.0, 0.0, 1.0);
                    step_r.combat_while_moving += 0.12 + 0.10 * spd_bonus;
                } else {
                    step_r.combat_while_moving += 0.03;
                }
            } else if (yerr_abs > 0.55 || perr_abs > 0.45) {
                double away = rl_clamp((yerr_abs - 0.55) / 1.5, 0.0, 1.0) +
                              rl_clamp((perr_abs - 0.45) / 0.8, 0.0, 1.0);
                step_r.aim_focus_penalty -= 0.05 * (0.4 + away);
            }
            if (env->prev_enemy_los) {
                step_r.aim_convergence +=
                    0.08 * rl_clamp(env->prev_aim_err_rad - ang_err_rad, -0.5, 0.5);
            }
            env->prev_aim_err_rad = ang_err_rad;
            if (!env->stats.had_first_shot) {
                step_r.time_to_first_shot_s -= 0.008;
                step_r.first_shot_latency -= 0.015;
            }
            step_r.positioning_aux += 0.02 * (1.0 - fabs((double)obs_out[26]));
            if (!env->prev_enemy_los) {
                /* Real kn_map_los enemy reveal event (corner clearing). */
                env->stats.enemy_reveal_events++;
                step_r.corner_clearing += 0.35;
            }
            if (!env->stats.had_first_contact) {
                env->stats.had_first_contact = 1;
                env->stats.time_to_first_contact_s = (double)(env->step_count + 1) * dt;
            }
            env->time_since_contact_s = 0.0;
        } else {
            env->prev_aim_err_rad = KN_RL_PI;
            env->time_since_contact_s += dt;
            if (env->stats.had_first_contact && !env->stats.had_first_shot) {
                step_r.first_shot_latency -= 0.004;
            }
            if (env->time_since_contact_s > 2.0) {
                step_r.time_to_contact -= 0.006;
            }
        }
        /* Reward open-sightline clearing while moving; penalize only direct nose-in wall staring. */
        if (fwd_ray > 0.45 && cur_hspd_post > 8.0) {
            step_r.corner_clearing += 0.008 * fwd_ray;
        } else if (fwd_ray < 0.16 && !has_los_now) {
            step_r.corner_clearing -= 0.004;
            if (step_wish_len > 0.3 && cur_hspd_post < 20.0) {
                step_r.stuck_penalty -= 0.04;
            }
        }
        env->prev_enemy_los = has_los_now;
    } else {
        env->prev_enemy_los = 0;
        env->prev_aim_err_rad = KN_RL_PI;
    }

    if (env->step_count + 1 >= env->max_steps) {
        int end_stuck =
            (env->stuck_s >= KN_RL_STUCK_TRIGGER_S ||
             (env->self.alive && hypot(env->self.vx, env->self.vz) <= 2.0))
                ? 1
                : 0;
        if (end_stuck) {
            step_r.stuck_penalty -= 0.50;
        }
    }

    step_r.total = step_r.alive_and_engaged + step_r.movement_efficiency + step_r.map_coverage +
                   step_r.corner_clearing + step_r.time_to_contact + step_r.objective_progress +
                   step_r.kills + step_r.deaths + step_r.damage_dealt + step_r.damage_taken +
                   step_r.time_to_objective + step_r.survival + step_r.accuracy +
                   step_r.positioning_aux + step_r.aim_convergence + step_r.shot_accuracy +
                   step_r.hit_rate + step_r.time_to_first_shot_s + step_r.shot_volume +
                   step_r.first_shot_latency + step_r.stuck_penalty +
                   step_r.bhop_speed + step_r.combat_while_moving + step_r.aim_focus_penalty;

    env->reward_terms.alive_and_engaged += step_r.alive_and_engaged;
    env->reward_terms.movement_efficiency += step_r.movement_efficiency;
    env->reward_terms.map_coverage += step_r.map_coverage;
    env->reward_terms.corner_clearing += step_r.corner_clearing;
    env->reward_terms.time_to_contact += step_r.time_to_contact;
    env->reward_terms.objective_progress += step_r.objective_progress;
    env->reward_terms.kills += step_r.kills;
    env->reward_terms.deaths += step_r.deaths;
    env->reward_terms.damage_dealt += step_r.damage_dealt;
    env->reward_terms.damage_taken += step_r.damage_taken;
    env->reward_terms.time_to_objective += step_r.time_to_objective;
    env->reward_terms.survival += step_r.survival;
    env->reward_terms.accuracy += step_r.accuracy;
    env->reward_terms.positioning_aux += step_r.positioning_aux;
    env->reward_terms.aim_convergence += step_r.aim_convergence;
    env->reward_terms.shot_accuracy += step_r.shot_accuracy;
    env->reward_terms.hit_rate += step_r.hit_rate;
    env->reward_terms.time_to_first_shot_s += step_r.time_to_first_shot_s;
    env->reward_terms.shot_volume += step_r.shot_volume;
    env->reward_terms.first_shot_latency += step_r.first_shot_latency;
    env->reward_terms.stuck_penalty += step_r.stuck_penalty;
    env->reward_terms.bhop_speed += step_r.bhop_speed;
    env->reward_terms.combat_while_moving += step_r.combat_while_moving;
    env->reward_terms.aim_focus_penalty += step_r.aim_focus_penalty;
    env->reward_terms.total += step_r.total;

    env->step_count++;
    env->stats.steps = env->step_count;
    env->stats.mean_speed = env->speed_accum / (double)env->step_count;
    if (env->stats.visible_enemy_ticks > 0) {
        env->stats.aim_convergence_rad =
            env->aim_err_rad_accum / (double)env->stats.visible_enemy_ticks;
        env->stats.aim_lock_pct =
            100.0 * (double)env->stats.aim_lock_ticks / (double)env->stats.visible_enemy_ticks;
    }
    if (env->stats.shots_fired > 0) {
        double acc_pct = 100.0 * (double)env->stats.shots_hit / (double)env->stats.shots_fired;
        env->stats.shot_accuracy_pct = acc_pct;
        env->stats.hit_rate_pct = acc_pct;
    }
    if (env->stats.alive_ticks > 0) {
        env->stats.moving_pct =
            100.0 * (double)env->stats.moving_ticks / (double)env->stats.alive_ticks;
        env->stats.stationary_alive_pct =
            100.0 * (double)env->stats.stationary_alive_ticks / (double)env->stats.alive_ticks;
    }
    env->stats.map_coverage_pct =
        100.0 * (double)env->stats.visited_cells /
        (double)(env->stats.navigable_cells > 0 ? env->stats.navigable_cells : 1u);
    double ep_s = (double)env->step_count * dt;
    if (ep_s > 1e-6) {
        env->stats.enemy_reveal_rate = (double)env->stats.enemy_reveal_events / (ep_s / 60.0);
        env->stats.kills_per_180s = (double)env->stats.kills * (180.0 / ep_s);
        env->stats.deaths_per_180s = (double)env->stats.deaths * (180.0 / ep_s);
    }
    if (env->step_count >= env->max_steps) {
        env->done = 1;
        env->stats.ended_stuck =
            (env->stuck_s >= KN_RL_STUCK_TRIGGER_S ||
             (env->self.alive && hypot(env->self.vx, env->self.vz) <= 2.0))
                ? 1
                : 0;
        if (!env->stats.had_first_contact) {
            env->stats.time_to_first_contact_s = ep_s;
        }
        if (!env->stats.had_first_shot) {
            env->stats.time_to_first_shot_s = ep_s;
        }
    }

    *reward_out = (float)step_r.total;
    *done_out = env->done;
    return 0;
}

int kn_rl_env_get_obs(const kn_rl_env_t *env, float obs_out[KN_RL_OBS_DIM]) {
    if (!env || !obs_out) return -1;
    memcpy(obs_out, env->last_obs, sizeof(env->last_obs));
    return 0;
}

void kn_rl_env_get_reward_terms(const kn_rl_env_t *env, kn_rl_reward_terms_t *out) {
    if (!env || !out) return;
    *out = env->reward_terms;
}

void kn_rl_env_get_stats(const kn_rl_env_t *env, kn_rl_episode_stats_t *out) {
    if (!env || !out) return;
    *out = env->stats;
}

int kn_rl_env_reward_terms_to_json(const kn_rl_reward_terms_t *t, char *buf, size_t cap) {
    if (!t || !buf || cap == 0) return -1;
    int n = snprintf(
        buf, cap,
        "{\"alive_and_engaged\":%.6f,\"movement_efficiency\":%.6f,\"map_coverage\":%.6f,"
        "\"corner_clearing\":%.6f,\"time_to_contact\":%.6f,\"objective_progress\":%.6f,"
        "\"kills\":%.6f,\"deaths\":%.6f,\"kill\":%.6f,\"death\":%.6f,"
        "\"damage_dealt\":%.6f,\"damage_taken\":%.6f,"
        "\"time_to_objective\":%.6f,\"survival\":%.6f,\"accuracy\":%.6f,"
        "\"positioning_aux\":%.6f,\"aim_convergence\":%.6f,\"shot_accuracy\":%.6f,"
        "\"hit_rate\":%.6f,\"time_to_first_shot_s\":%.6f,\"shot_volume\":%.6f,"
        "\"first_shot_latency\":%.6f,\"stuck_penalty\":%.6f,\"bhop_speed\":%.6f,"
        "\"combat_while_moving\":%.6f,\"aim_focus_penalty\":%.6f,\"total\":%.6f}",
        t->alive_and_engaged, t->movement_efficiency, t->map_coverage, t->corner_clearing,
        t->time_to_contact, t->objective_progress, t->kills, t->deaths, t->kills, t->deaths,
        t->damage_dealt, t->damage_taken, t->time_to_objective, t->survival, t->accuracy,
        t->positioning_aux, t->aim_convergence, t->shot_accuracy, t->hit_rate,
        t->time_to_first_shot_s, t->shot_volume, t->first_shot_latency, t->stuck_penalty,
        t->bhop_speed, t->combat_while_moving, t->aim_focus_penalty, t->total);
    if (n < 0 || (size_t)n >= cap) return -1;
    return n;
}

int kn_rl_nextbot_action(const kn_rl_env_t *env, float action_out[KN_RL_ACT_DIM]) {
    if (!env || !action_out) return -1;
    for (int i = 0; i < KN_RL_ACT_DIM; i++) action_out[i] = 0.0f;

    const kn_bot_features_t *f = &env->last_features;
    double dt = (env->dt_s > 1e-6) ? env->dt_s : 0.05;
    const double NB_VISION_FOV_HALF = KN_RL_PI * 0.25; /* 90 deg FOV (Krunker v7.1.4 NextBot) */

    /* State machine: Hide -> Attack -> Objective/Hunt. */
    int hide_state = (f->hp_ratio < 0.30f && env->damage_memory_s > 0.0) ? 1 : 0;
    int in_fov = (f->has_enemy && f->enemy_los &&
                  (fabs((double)f->enemy_yaw_err) <= NB_VISION_FOV_HALF || env->has_damaged_from))
                     ? 1
                     : 0;

    double desired_yaw_err = (double)f->goal_yaw_err;
    double desired_pitch_err = -(double)env->self.pitch;
    int fire = 0;
    int ads = 0;
    int reload = 0;
    int melee = 0;
    double move_z = 1.0;
    double move_x = 0.0;

    if (hide_state) {
        /* Hide: retreat away from last damage source for up to 2.5s while reloading. */
        desired_yaw_err = rl_wrap_pi((double)f->threat_yaw_err + KN_RL_PI);
        move_z = 1.0;
        move_x = (sin(env->strafe_phase) >= 0.0) ? 0.65 : -0.65;
        if (f->ammo_ratio < 0.75f && !f->reload_active) reload = 1;
    } else if (in_fov) {
        /* Attack: velocity lead + decaying aim error (max 0.12 rad, 350ms period) + 0.03 rad LOF gate. */
        double dist = (double)f->enemy_dist;
        double lead_t = rl_clamp(dist / 650.0, 0.0, 0.18);
        double lead_dx = (double)f->enemy_rel_pos[0] + (double)f->enemy_rel_vel[0] * lead_t;
        double lead_dz = (double)f->enemy_rel_pos[2] + (double)f->enemy_rel_vel[2] * lead_t;
        double lead_yaw = atan2(-lead_dx, -lead_dz);
        double raw_yaw_err = rl_wrap_pi(lead_yaw - env->self.yaw);

        /* Decaying aim error updated every 350ms (7 ticks at 50ms). */
        uint32_t bucket = env->step_count / 7u;
        double decay = rl_clamp(1.0 - 0.12 * (double)(env->step_count % 7u), 0.20, 1.0);
        double jitter = (((double)((bucket * 2654435761u) & 0xFFu) / 255.0) - 0.5) * 2.0;
        double aim_err = 0.12 * decay * jitter;

        desired_yaw_err = rl_wrap_pi(raw_yaw_err + aim_err * 0.25);
        desired_pitch_err = (double)f->enemy_pitch_err;
        ads = (dist > 12.0) ? 1 : 0;

        /* Real 0.03 rad LOF fire gate (+ angular radius of target body). */
        double lof_gate = 0.03 + atan2(4.0, dist > 1.0 ? dist : 1.0);
        if (fabs(raw_yaw_err) <= lof_gate && fabs(desired_pitch_err) <= lof_gate * 1.35) {
            fire = 1;
        }
        if (dist <= 13.5) {
            melee = 1;
        }
        move_x = (sin(env->strafe_phase) >= 0.0) ? 0.85 : -0.85;
        move_z = (dist > 28.0) ? 0.85 : ((dist < 14.0) ? -0.35 : 0.25);
    } else if (env->has_damaged_from) {
        /* Damage stimulus: turn toward attacker even if outside 90 deg FOV. */
        desired_yaw_err = (double)f->threat_yaw_err;
        move_z = 0.7;
        move_x = (sin(env->strafe_phase) >= 0.0) ? 0.7 : -0.7;
    } else {
        /* Objective / Hunt: nav-goal pursuit + wall-avoidance / replan on stuck. */
        if (f->rays_8[0] < 0.32f || f->arc_clearance < 0.24f || f->stuck_ratio > 0.35f) {
            float right_open = f->rays_8[1] + f->rays_8[2];
            float left_open = f->rays_8[7] + f->rays_8[6];
            desired_yaw_err = (right_open >= left_open) ? -1.15 : 1.15;
            move_x = (right_open >= left_open) ? 0.85 : -0.85;
            move_z = 0.50;
        }
        if (f->ammo_ratio < 0.35f && !f->reload_active) {
            reload = 1;
        }
    }

    /* NextBot turn rate cap: 0.012-0.035 rad/tick scaled for 50ms RL tick. */
    double max_turn_step = in_fov ? 0.16 : 0.14;
    double step_yaw = rl_clamp(desired_yaw_err, -max_turn_step, max_turn_step);
    double yaw_norm = rl_clamp(step_yaw / (KN_RL_AIM_YAW_RATE * dt), -0.98, 0.98);
    double pitch_norm = rl_clamp(desired_pitch_err / (KN_RL_AIM_PITCH_RATE * dt), -0.98, 0.98);
    double hspd = hypot(env->self.vx, env->self.vz);

    /* Slide-hop: jump on landing, crouch on slide. */
    int jump = (env->self.on_ground && move_z > 0.45 && f->arc_clearance > 0.28f && hspd > 22.0) ? 1 : 0;
    int crouch = (env->self.on_ground && env->self.can_slide && hspd > 28.0 && f->arc_clearance > 0.38f && !jump) ? 1 : 0;

    action_out[0] = (float)atanh(rl_clamp(move_z, -0.98, 0.98));
    action_out[1] = (float)atanh(rl_clamp(move_x, -0.98, 0.98));
    action_out[2] = jump ? 3.0f : -3.0f;
    action_out[3] = crouch ? 3.0f : -3.0f;
    action_out[4] = fire ? 4.0f : -4.0f;
    action_out[5] = (float)atanh(yaw_norm);
    action_out[6] = (float)atanh(pitch_norm);
    action_out[7] = reload ? 3.0f : -3.0f;
    action_out[8] = (float)atanh(rl_clamp(move_x * 0.5, -0.95, 0.95));
    action_out[9] = ads ? 3.0f : -3.0f;
    action_out[10] = -3.0f;
    action_out[11] = melee ? 3.0f : -3.0f;
    action_out[12] = 2.0f;
    action_out[13] = 2.0f;
    return 0;
}

int kn_rl_policy_load_file(const char *weights_path) {
    if (!weights_path || weights_path[0] == '\0') return -1;
    if (kr_bot_core_init() != KR_BOT_OK) return -1;
    if (kr_bot_core_load_krbot_file(weights_path) != KR_BOT_OK) return -1;
    return 0;
}

int kn_rl_policy_infer_action(const float obs[KN_RL_OBS_DIM], float action_out[KN_RL_ACT_DIM]) {
    if (!obs || !action_out) return -1;
    if (kr_bot_core_infer_raw(obs, KN_RL_OBS_DIM, action_out, KN_RL_ACT_DIM) != KR_BOT_OK) {
        return -1;
    }
    return 0;
}

int kn_rl_env_verify_policy_parity(kn_rl_env_t *env, const char *weights_path, uint64_t seed,
                                   int map_index, uint32_t steps, double *max_obs_err_out,
                                   double *max_act_err_out) {
    if (!env || !weights_path || !max_obs_err_out || !max_act_err_out) return -1;
    if (kn_rl_policy_load_file(weights_path) != 0) return -1;

    float obs[KN_RL_OBS_DIM];
    if (kn_rl_env_reset(env, seed, map_index, obs) != 0) return -1;

    /* Also exercise a live kn_policy_ctx_t sharing the exact same map & weights. */
    kn_policy_ctx_t *pctx = kn_policy_ctx_create();
    if (!pctx) return -1;
    if (kn_policy_ctx_init(pctx, weights_path) != 0) {
        kn_policy_ctx_destroy(pctx);
        return -1;
    }
    if (env->map_loaded) {
        kn_policy_ctx_set_shared_map(pctx, &env->map, map_index);
    }

    double max_obs_err = 0.0;
    double max_act_err = 0.0;

    for (uint32_t s = 0; s < steps; s++) {
        /* 1. Recompute canonical observation via kn_policy_build_feature_vector. */
        float obs_ref[KN_RL_OBS_DIM];
        kn_policy_build_feature_vector(&env->last_features, obs_ref);
        for (int i = 0; i < KN_RL_OBS_DIM; i++) {
            double err = fabs((double)obs[i] - (double)obs_ref[i]);
            if (err > max_obs_err) max_obs_err = err;
        }

        /* 2. Run inference via both raw and decision entrypoints of kr_bot_core. */
        float act_raw[KN_RL_ACT_DIM];
        KrBotDecision dec;
        memset(&dec, 0, sizeof(dec));
        if (kr_bot_core_infer_raw(obs, KN_RL_OBS_DIM, act_raw, KN_RL_ACT_DIM) != KR_BOT_OK ||
            kr_bot_core_infer(obs_ref, KN_RL_OBS_DIM, &dec) != KR_BOT_OK) {
            kn_policy_ctx_destroy(pctx);
            return -1;
        }
        for (int j = 0; j < KN_RL_ACT_DIM; j++) {
            double err = fabs((double)act_raw[j] - (double)dec.raw[j]);
            if (err > max_act_err) max_act_err = err;
        }

        /* 3. Sync live kn_policy_ctx_t on the first tick to confirm live-bot compatibility. */
        if (s == 0) {
            kn_policy_peer_t self_p;
            memset(&self_p, 0, sizeof(self_p));
            self_p.sid = env->self.sid;
            self_p.x = env->self.x;
            self_p.y = env->self.y;
            self_p.z = env->self.z;
            self_p.vx = env->self.vx;
            self_p.vy = env->self.vy;
            self_p.vz = env->self.vz;
            self_p.yaw = env->self.yaw;
            self_p.pitch = env->self.pitch;
            self_p.hp = env->self.hp;
            self_p.max_hp = env->self.max_hp;
            self_p.weapon = env->self.weapon;
            self_p.on_ground = env->self.on_ground;
            self_p.crouching = env->self.crouching;
            self_p.alive = env->self.alive;
            self_p.is_self = 1;
            self_p.seen = 1;
            kn_policy_ctx_update_peer(pctx, &self_p);
            kn_policy_ctx_set_self_sid(pctx, self_p.sid);
            double pm = 0.0, ym = 0.0;
            int md = -1, sh = 0, rl = 0;
            if (kn_policy_ctx_input(pctx, env->dt_s * 1000.0, &pm, &ym, &md, &sh, &rl) != 0) {
                kn_policy_ctx_destroy(pctx);
                return -1;
            }
        }

        float reward = 0.0f;
        int done = 0;
        if (kn_rl_env_step(env, act_raw, obs, &reward, &done) != 0) {
            kn_policy_ctx_destroy(pctx);
            return -1;
        }
        if (done) break;
    }

    kn_policy_ctx_destroy(pctx);
    /* Restore loaded weights in kr_bot_core in case destroying the temporary
     * kn_policy_ctx_t decremented g_core_refs to 0 and shut down kr_bot_core. */
    if (kn_rl_policy_load_file(weights_path) != 0) return -1;
    *max_obs_err_out = max_obs_err;
    *max_act_err_out = max_act_err;
    return 0;
}

#ifdef KN_RL_ENV_MAIN
static double rl_now_s(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

int main(int argc, char **argv) {
    const char *weights = (argc > 1) ? argv[1]
                                     : "/var/tmp/krunk-data/aim_training/champion.krbot";
    kn_rl_env_t env;
    if (kn_rl_env_init(&env, NULL) != 0) {
        fprintf(stderr, "kn_rl_env: init failed\n");
        return 1;
    }
    double max_obs_err = 0.0, max_act_err = 0.0;
    if (kn_rl_env_verify_policy_parity(&env, weights, 101ULL, 0, 200u, &max_obs_err, &max_act_err) != 0) {
        fprintf(stderr, "kn_rl_env: parity check failed\n");
        kn_rl_env_destroy(&env);
        return 1;
    }
    printf("kn_rl_env_selftest: obs_parity=%.3e act_parity=%.3e map_boxes=%d\n",
           max_obs_err, max_act_err, env.stats.map_boxes);

    /* Benchmark 6000 steps across 10 seeds (101..1010). */
    double t0 = rl_now_s();
    uint64_t total_steps = 0;
    kn_rl_reward_terms_t agg;
    memset(&agg, 0, sizeof(agg));
    for (int i = 0; i < 10; i++) {
        uint64_t seed = (uint64_t)(101 * (i + 1));
        float obs[KN_RL_OBS_DIM];
        float act[KN_RL_ACT_DIM];
        if (kn_rl_env_reset(&env, seed, i % 5, obs) != 0) return 1;
        for (uint32_t s = 0; s < KN_RL_DEFAULT_MAX_STEPS; s++) {
            if (kn_rl_policy_infer_action(obs, act) != 0) return 1;
            float r = 0.0f;
            int done = 0;
            if (kn_rl_env_step(&env, act, obs, &r, &done) != 0) return 1;
            total_steps++;
            if (done) break;
        }
        kn_rl_reward_terms_t rt;
        kn_rl_env_get_reward_terms(&env, &rt);
        agg.objective_progress += rt.objective_progress;
        agg.kills += rt.kills;
        agg.deaths += rt.deaths;
        agg.damage_dealt += rt.damage_dealt;
        agg.damage_taken += rt.damage_taken;
        agg.time_to_objective += rt.time_to_objective;
        agg.survival += rt.survival;
        agg.accuracy += rt.accuracy;
        agg.movement_efficiency += rt.movement_efficiency;
        agg.positioning_aux += rt.positioning_aux;
        agg.shot_volume += rt.shot_volume;
        agg.first_shot_latency += rt.first_shot_latency;
        agg.stuck_penalty += rt.stuck_penalty;
        agg.total += rt.total;
    }
    double elapsed = rl_now_s() - t0;
    printf("kn_rl_env_bench: steps=%llu elapsed_s=%.4f steps_per_sec=%.1f\n",
           (unsigned long long)total_steps, elapsed, (double)total_steps / (elapsed > 1e-9 ? elapsed : 1e-9));
    char json_buf[1024];
    kn_rl_env_reward_terms_to_json(&agg, json_buf, sizeof(json_buf));
    printf("kn_rl_env_rewards_10ep: %s\n", json_buf);
    kn_rl_env_destroy(&env);
    return (max_obs_err == 0.0 && max_act_err == 0.0) ? 0 : 1;
}
#endif /* KN_RL_ENV_MAIN */
