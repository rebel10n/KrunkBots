/*
 * kn_explore.c - Pure C11 Non-Competitive & Competitive 38-Mode Explorer,
 * Frontier Coverage Evaluator, Per-Mode Objective Handlers, KRDEMO1 + JSONL
 * Emitter, and Mode Dataset Manifest Builder.
 *
 * Build:
 *   cc -std=c11 -O3 -Wall -Wextra -Werror -o kn_explore kn_explore.c -lz -lm
 *
 * Zero Python. Plain ASCII only.
 */

#include "kn_common.h"
#include "kn_explore.h"
#include <zlib.h>

#define KN_EXP_MAX_COLLIDERS 1024
#define KN_EXP_MAX_SPAWNS    32
#define KN_EXP_MAX_OBJS      16
#define KN_EXP_MAX_WAYPOINTS 256
#define KN_EXP_MAX_GRID      96
#define KN_EXP_CELL_SIZE     24.0
#define KN_EXP_COL_GRID      32
#define KN_EXP_COL_PAD       4.0
#define KN_EXP_KRDEMO_BATCH  256
#define KN_EXP_NUM_MAPS      7

static const char *KN_MAP_SLUGS[KN_EXP_NUM_MAPS] = {
    "burg", "littletown", "sandstorm", "subzero", "undergrowth", "shipment", "freight"
};

/* ==================== Deterministic PRNG (xorshift64*) ==================== */

typedef struct {
    uint64_t s;
} kn_rng;

static inline uint64_t rng_next(kn_rng *r) {
    uint64_t x = r->s ? r->s : 0x9e3779b97f4a7c15ULL;
    x ^= x >> 12;
    x ^= x << 25;
    x ^= x >> 27;
    r->s = x;
    return x * 2685821657736338717ULL;
}

static inline double rng_f01(kn_rng *r) {
    return (double)(rng_next(r) >> 11) * (1.0 / 9007199254740992.0);
}

static inline int rng_int(kn_rng *r, int n) {
    if (n <= 1) return 0;
    return (int)(rng_next(r) % (uint64_t)n);
}

/* ==================== Real Map Geometry & Traversable Grid ==================== */

typedef struct {
    double min_x, max_x;
    double min_y, max_y;
    double min_z, max_z;
} exp_aabb;

typedef struct {
    char slug[32];
    int map_index;
    double bounds_min[3];
    double bounds_max[3];
    exp_aabb colliders[KN_EXP_MAX_COLLIDERS];
    int collider_count;
    double spawns[KN_EXP_MAX_SPAWNS][3];
    int spawn_count;
    double objectives[KN_EXP_MAX_OBJS][3];
    int objective_count;
    double waypoints[KN_EXP_MAX_WAYPOINTS][3];
    int waypoint_count;

    /* 2D spatial hash grid over colliders (CSR layout) */
    int col_gx, col_gz;
    double col_cell_x, col_cell_z;
    int col_offsets[KN_EXP_COL_GRID * KN_EXP_COL_GRID + 1];
    int *col_indices;

    /* 2D traversability grid (BFS-connected to spawns) */
    int gx, gz;
    double cell_size;
    uint8_t traversable[KN_EXP_MAX_GRID * KN_EXP_MAX_GRID];
    double cell_y[KN_EXP_MAX_GRID * KN_EXP_MAX_GRID];
    int traversable_count;
    int trav_cells[KN_EXP_MAX_GRID * KN_EXP_MAX_GRID]; /* flat indices of traversable cells */
} exp_map;

static void free_exp_map(exp_map *m) {
    free(m->col_indices);
    m->col_indices = NULL;
}

static void build_collider_grid(exp_map *m) {
    free(m->col_indices);
    m->col_indices = NULL;
    memset(m->col_offsets, 0, sizeof(m->col_offsets));
    m->col_gx = 0;
    m->col_gz = 0;
    m->col_cell_x = 0.0;
    m->col_cell_z = 0.0;

    if (m->collider_count <= 0) return;
    double span_x = m->bounds_max[0] - m->bounds_min[0];
    double span_z = m->bounds_max[2] - m->bounds_min[2];
    if (span_x <= 0.0 || span_z <= 0.0) return;

    int gx = KN_EXP_COL_GRID;
    int gz = KN_EXP_COL_GRID;
    double cx_sz = span_x / (double)gx;
    double cz_sz = span_z / (double)gz;
    int ncells = gx * gz;

    int counts[KN_EXP_COL_GRID * KN_EXP_COL_GRID];
    memset(counts, 0, (size_t)ncells * sizeof(int));

    for (int i = 0; i < m->collider_count; ++i) {
        const exp_aabb *b = &m->colliders[i];
        int x0 = (int)floor((b->min_x - KN_EXP_COL_PAD - m->bounds_min[0]) / cx_sz);
        int x1 = (int)floor((b->max_x + KN_EXP_COL_PAD - m->bounds_min[0]) / cx_sz);
        int z0 = (int)floor((b->min_z - KN_EXP_COL_PAD - m->bounds_min[2]) / cz_sz);
        int z1 = (int)floor((b->max_z + KN_EXP_COL_PAD - m->bounds_min[2]) / cz_sz);
        if (x0 < 0) x0 = 0;
        if (x1 >= gx) x1 = gx - 1;
        if (z0 < 0) z0 = 0;
        if (z1 >= gz) z1 = gz - 1;
        if (x0 > x1 || z0 > z1) continue;
        for (int cz = z0; cz <= z1; ++cz) {
            int row = cz * gx;
            for (int cx = x0; cx <= x1; ++cx) {
                counts[row + cx]++;
            }
        }
    }

    int total = 0;
    for (int c = 0; c < ncells; ++c) {
        m->col_offsets[c] = total;
        total += counts[c];
    }
    m->col_offsets[ncells] = total;
    if (total <= 0) return;

    m->col_indices = (int *)malloc((size_t)total * sizeof(int));
    if (!m->col_indices) {
        memset(m->col_offsets, 0, sizeof(m->col_offsets));
        return;
    }

    int cursor[KN_EXP_COL_GRID * KN_EXP_COL_GRID];
    memcpy(cursor, m->col_offsets, (size_t)ncells * sizeof(int));

    for (int i = 0; i < m->collider_count; ++i) {
        const exp_aabb *b = &m->colliders[i];
        int x0 = (int)floor((b->min_x - KN_EXP_COL_PAD - m->bounds_min[0]) / cx_sz);
        int x1 = (int)floor((b->max_x + KN_EXP_COL_PAD - m->bounds_min[0]) / cx_sz);
        int z0 = (int)floor((b->min_z - KN_EXP_COL_PAD - m->bounds_min[2]) / cz_sz);
        int z1 = (int)floor((b->max_z + KN_EXP_COL_PAD - m->bounds_min[2]) / cz_sz);
        if (x0 < 0) x0 = 0;
        if (x1 >= gx) x1 = gx - 1;
        if (z0 < 0) z0 = 0;
        if (z1 >= gz) z1 = gz - 1;
        if (x0 > x1 || z0 > z1) continue;
        for (int cz = z0; cz <= z1; ++cz) {
            int row = cz * gx;
            for (int cx = x0; cx <= x1; ++cx) {
                m->col_indices[cursor[row + cx]++] = i;
            }
        }
    }

    m->col_gx = gx;
    m->col_gz = gz;
    m->col_cell_x = cx_sz;
    m->col_cell_z = cz_sz;
}

static char *read_file_all(const char *path) {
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
    return buf;
}

static bool map_has_floor_at(const exp_map *m, double x, double z, double ref_y, double *out_y) {
    bool found = false;
    double best_dy = 1e9;
    double best_y = ref_y;
    if (m->col_indices && m->col_gx > 0 && m->col_gz > 0) {
        int cx = (int)floor((x - m->bounds_min[0]) / m->col_cell_x);
        int cz = (int)floor((z - m->bounds_min[2]) / m->col_cell_z);
        if (cx < 0) cx = 0;
        if (cx >= m->col_gx) cx = m->col_gx - 1;
        if (cz < 0) cz = 0;
        if (cz >= m->col_gz) cz = m->col_gz - 1;
        int cell = cz * m->col_gx + cx;
        int start = m->col_offsets[cell];
        int end = m->col_offsets[cell + 1];
        for (int k = start; k < end; ++k) {
            const exp_aabb *b = &m->colliders[m->col_indices[k]];
            if (x >= b->min_x - 2.0 && x <= b->max_x + 2.0 &&
                z >= b->min_z - 2.0 && z <= b->max_z + 2.0) {
                double top_y = b->max_y;
                double dy = fabs(top_y - ref_y);
                if (dy < 48.0 && dy < best_dy) {
                    best_dy = dy;
                    best_y = top_y;
                    found = true;
                }
            }
        }
    } else {
        for (int i = 0; i < m->collider_count; ++i) {
            const exp_aabb *b = &m->colliders[i];
            if (x >= b->min_x - 2.0 && x <= b->max_x + 2.0 &&
                z >= b->min_z - 2.0 && z <= b->max_z + 2.0) {
                double top_y = b->max_y;
                double dy = fabs(top_y - ref_y);
                if (dy < 48.0 && dy < best_dy) {
                    best_dy = dy;
                    best_y = top_y;
                    found = true;
                }
            }
        }
    }
    if (out_y) *out_y = best_y;
    return found;
}

static bool map_blocked_wall(const exp_map *m, double x, double y, double z, double r) {
    double lo = y + 3.0;
    double hi = y + 11.5;
    if (m->col_indices && m->col_gx > 0 && m->col_gz > 0 && r <= KN_EXP_COL_PAD) {
        int cx = (int)floor((x - m->bounds_min[0]) / m->col_cell_x);
        int cz = (int)floor((z - m->bounds_min[2]) / m->col_cell_z);
        if (cx < 0) cx = 0;
        if (cx >= m->col_gx) cx = m->col_gx - 1;
        if (cz < 0) cz = 0;
        if (cz >= m->col_gz) cz = m->col_gz - 1;
        int cell = cz * m->col_gx + cx;
        int start = m->col_offsets[cell];
        int end = m->col_offsets[cell + 1];
        for (int k = start; k < end; ++k) {
            const exp_aabb *b = &m->colliders[m->col_indices[k]];
            if (x + r > b->min_x && x - r < b->max_x &&
                z + r > b->min_z && z - r < b->max_z &&
                hi > b->min_y && lo < b->max_y) {
                return true;
            }
        }
        return false;
    }
    for (int i = 0; i < m->collider_count; ++i) {
        const exp_aabb *b = &m->colliders[i];
        if (x + r > b->min_x && x - r < b->max_x &&
            z + r > b->min_z && z - r < b->max_z &&
            hi > b->min_y && lo < b->max_y) {
            return true;
        }
    }
    return false;
}

static void cell_center(const exp_map *m, int cx, int cz, double *ox, double *oz) {
    *ox = m->bounds_min[0] + ((double)cx + 0.5) * m->cell_size;
    *oz = m->bounds_min[2] + ((double)cz + 0.5) * m->cell_size;
}

static bool world_to_cell(const exp_map *m, double x, double z, int *ocx, int *ocz) {
    int cx = (int)floor((x - m->bounds_min[0]) / m->cell_size);
    int cz = (int)floor((z - m->bounds_min[2]) / m->cell_size);
    if (cx < 0 || cx >= m->gx || cz < 0 || cz >= m->gz) return false;
    *ocx = cx;
    *ocz = cz;
    return true;
}

static void build_traversable_grid(exp_map *m) {
    double span_x = m->bounds_max[0] - m->bounds_min[0];
    double span_z = m->bounds_max[2] - m->bounds_min[2];
    m->cell_size = KN_EXP_CELL_SIZE;
    if (span_x / m->cell_size > KN_EXP_MAX_GRID - 1) m->cell_size = span_x / (double)(KN_EXP_MAX_GRID - 1);
    if (span_z / m->cell_size > KN_EXP_MAX_GRID - 1) m->cell_size = span_z / (double)(KN_EXP_MAX_GRID - 1);
    m->gx = (int)ceil(span_x / m->cell_size);
    m->gz = (int)ceil(span_z / m->cell_size);
    if (m->gx > KN_EXP_MAX_GRID) m->gx = KN_EXP_MAX_GRID;
    if (m->gz > KN_EXP_MAX_GRID) m->gz = KN_EXP_MAX_GRID;

    double ref_y = (m->spawn_count > 0) ? m->spawns[0][1] : (m->bounds_min[1] + 10.0);
    uint8_t cand[KN_EXP_MAX_GRID * KN_EXP_MAX_GRID];
    memset(cand, 0, sizeof(cand));
    memset(m->traversable, 0, sizeof(m->traversable));

    for (int cz = 0; cz < m->gz; ++cz) {
        for (int cx = 0; cx < m->gx; ++cx) {
            double wx, wz, fy = ref_y;
            cell_center(m, cx, cz, &wx, &wz);
            int idx = cz * m->gx + cx;
            m->cell_y[idx] = ref_y;
            if (map_has_floor_at(m, wx, wz, ref_y, &fy) && !map_blocked_wall(m, wx, fy, wz, 2.5)) {
                cand[idx] = 1;
                m->cell_y[idx] = fy;
            }
        }
    }

    /* Seed BFS from all real spawns, objectives, and nav waypoints */
    int q[KN_EXP_MAX_GRID * KN_EXP_MAX_GRID];
    int qh = 0, qt = 0;
    for (int i = 0; i < m->spawn_count; ++i) {
        int cx, cz;
        if (world_to_cell(m, m->spawns[i][0], m->spawns[i][2], &cx, &cz)) {
            int idx = cz * m->gx + cx;
            if (!m->traversable[idx]) {
                m->traversable[idx] = 1;
                m->cell_y[idx] = m->spawns[i][1];
                q[qt++] = idx;
            }
        }
    }
    for (int i = 0; i < m->objective_count; ++i) {
        int cx, cz;
        if (world_to_cell(m, m->objectives[i][0], m->objectives[i][2], &cx, &cz)) {
            int idx = cz * m->gx + cx;
            if (!m->traversable[idx]) {
                m->traversable[idx] = 1;
                m->cell_y[idx] = m->objectives[i][1];
                q[qt++] = idx;
            }
        }
    }
    for (int i = 0; i < m->waypoint_count; ++i) {
        int cx, cz;
        if (world_to_cell(m, m->waypoints[i][0], m->waypoints[i][2], &cx, &cz)) {
            int idx = cz * m->gx + cx;
            if (!m->traversable[idx]) {
                m->traversable[idx] = 1;
                m->cell_y[idx] = m->waypoints[i][1];
                q[qt++] = idx;
            }
        }
    }

    static const int d4x[4] = {1, -1, 0, 0};
    static const int d4z[4] = {0, 0, 1, -1};
    while (qh < qt) {
        int cur = q[qh++];
        int cx = cur % m->gx;
        int cz = cur / m->gx;
        for (int k = 0; k < 4; ++k) {
            int nx = cx + d4x[k];
            int nz = cz + d4z[k];
            if (nx < 0 || nx >= m->gx || nz < 0 || nz >= m->gz) continue;
            int nidx = nz * m->gx + nx;
            if (cand[nidx] && !m->traversable[nidx]) {
                m->traversable[nidx] = 1;
                q[qt++] = nidx;
            }
        }
    }

    m->traversable_count = 0;
    for (int idx = 0; idx < m->gx * m->gz; ++idx) {
        if (m->traversable[idx]) {
            m->trav_cells[m->traversable_count++] = idx;
        }
    }
}

static bool load_exp_map(const char *geom_dir, const char *slug, exp_map *m) {
    memset(m, 0, sizeof(*m));
    snprintf(m->slug, sizeof(m->slug), "%s", slug);
    char path[512];
    snprintf(path, sizeof(path), "%s/%s.json", geom_dir, slug);
    char *buf = read_file_all(path);
    if (!buf) return false;

    int64_t mi = 0;
    if (kn_json_get_int(buf, "map_index", &mi)) m->map_index = (int)mi;
    kn_json_get_double_array(buf, "bounds_min", m->bounds_min, 3);
    kn_json_get_double_array(buf, "bounds_max", m->bounds_max, 3);

    const char *cp = strstr(buf, "\"colliders\":[");
    if (cp) {
        cp += strlen("\"colliders\":[");
        while (*cp && *cp != ']' && m->collider_count < KN_EXP_MAX_COLLIDERS) {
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
                    exp_aabb *b = &m->colliders[m->collider_count++];
                    b->min_x = x - hx; b->max_x = x + hx;
                    b->min_y = y - hy; b->max_y = y + hy;
                    b->min_z = z - hz; b->max_z = z + hz;
                }
            }
            cp = end + 1;
        }
    }

    const char *sp = strstr(buf, "\"spawns\":[");
    if (sp) {
        sp += strlen("\"spawns\":[");
        while (*sp && *sp != ']' && m->spawn_count < KN_EXP_MAX_SPAWNS) {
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
                    memcpy(m->spawns[m->spawn_count++], p3, sizeof(p3));
                }
            }
            sp = end + 1;
        }
    }

    const char *op = strstr(buf, "\"objectives\":[");
    if (op) {
        op += strlen("\"objectives\":[");
        while (*op && *op != ']' && m->objective_count < KN_EXP_MAX_OBJS) {
            const char *obj = strchr(op, '{');
            if (!obj) break;
            const char *end = strchr(obj, '}');
            if (!end) break;
            if (op < obj && memchr(op, ']', (size_t)(obj - op)) != NULL) break;
            size_t len = (size_t)(end - obj + 1);
            char tmp[256];
            if (len < sizeof(tmp)) {
                memcpy(tmp, obj, len);
                tmp[len] = '\0';
                double p3[3];
                if (kn_json_get_double_array(tmp, "pos", p3, 3)) {
                    memcpy(m->objectives[m->objective_count++], p3, sizeof(p3));
                }
            }
            op = end + 1;
        }
    }

    const char *np = strstr(buf, "\"nav_samples\":[");
    if (np) {
        const char *wp = np;
        while ((wp = strstr(wp, "\"waypoints\":[")) != NULL && m->waypoint_count < KN_EXP_MAX_WAYPOINTS) {
            wp += strlen("\"waypoints\":[");
            while (*wp && *wp != ']' && m->waypoint_count < KN_EXP_MAX_WAYPOINTS) {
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
                    m->waypoints[m->waypoint_count][0] = x;
                    m->waypoints[m->waypoint_count][1] = y;
                    m->waypoints[m->waypoint_count][2] = z;
                    m->waypoint_count++;
                }
                wp = cl + 1;
            }
        }
    }

    free(buf);
    build_collider_grid(m);
    build_traversable_grid(m);
    return m->traversable_count > 0;
}

/* ==================== Exploration Policy & Per-Mode Objective Handlers ==================== */

static void compute_8_rays(const exp_map *m, double x, double y, double z, double yaw, double rays[8]) {
    const double max_d = 140.0;
    const double step = 12.0;
    for (int i = 0; i < 8; ++i) {
        double a = yaw + (double)i * (KN_PI * 0.25);
        double dx = sin(a);
        double dz = cos(a);
        double d = max_d;
        for (double t = step; t <= max_d; t += step) {
            double px = x + dx * t;
            double pz = z + dz * t;
            if (px < m->bounds_min[0] || px > m->bounds_max[0] ||
                pz < m->bounds_min[2] || pz > m->bounds_max[2] ||
                map_blocked_wall(m, px, y, pz, 2.0)) {
                d = t;
                break;
            }
        }
        rays[i] = d / max_d;
    }
}

typedef struct {
    int cells[KN_EXP_MAX_GRID * KN_EXP_MAX_GRID];
    int pos[KN_EXP_MAX_GRID * KN_EXP_MAX_GRID];
    int count;
} frontier_set;

static void frontier_reset(frontier_set *f) {
    f->count = 0;
    memset(f->pos, -1, sizeof(f->pos));
}

static void frontier_remove(frontier_set *f, int idx) {
    int p = f->pos[idx];
    if (p < 0) return;
    int last = f->cells[--f->count];
    f->cells[p] = last;
    f->pos[last] = p;
    f->pos[idx] = -1;
}

static void frontier_mark_visited(const exp_map *m, uint8_t *ep_vis, frontier_set *f, int cidx) {
    static const int d4x[4] = {1, -1, 0, 0};
    static const int d4z[4] = {0, 0, 1, -1};
    ep_vis[cidx] = 1;
    frontier_remove(f, cidx);
    int cx = cidx % m->gx;
    int cz = cidx / m->gx;
    for (int d = 0; d < 4; ++d) {
        int nx = cx + d4x[d];
        int nz = cz + d4z[d];
        if (nx < 0 || nx >= m->gx || nz < 0 || nz >= m->gz) continue;
        int nidx = nz * m->gx + nx;
        if (m->traversable[nidx] && !ep_vis[nidx] && f->pos[nidx] < 0) {
            f->pos[nidx] = f->count;
            f->cells[f->count++] = nidx;
        }
    }
}

static bool pick_frontier_cell(const exp_map *m, const uint8_t *visited, const frontier_set *f,
                               double px, double pz, kn_rng *rng, double out[3]) {
    double best_score = -1e18;
    int best_idx = -1;

    for (int k = 0; k < f->count; ++k) {
        int idx = f->cells[k];
        if (visited[idx]) continue;
        int cx = idx % m->gx;
        int cz = idx / m->gx;
        double wx, wz;
        cell_center(m, cx, cz, &wx, &wz);
        double dist = hypot(wx - px, wz - pz);
        double score = -dist + rng_f01(rng) * 35.0;
        if (score > best_score) {
            best_score = score;
            best_idx = idx;
        }
    }

    /* Fallback to any unvisited traversable cell */
    if (best_idx < 0) {
        for (int tries = 0; tries < 24; ++tries) {
            int idx = m->trav_cells[rng_int(rng, m->traversable_count)];
            if (!visited[idx]) { best_idx = idx; break; }
        }
    }
    if (best_idx < 0) {
        best_idx = m->trav_cells[rng_int(rng, m->traversable_count)];
    }

    int cx = best_idx % m->gx;
    int cz = best_idx / m->gx;
    cell_center(m, cx, cz, &out[0], &out[2]);
    out[1] = m->cell_y[best_idx];
    return true;
}

static void pick_random_traversable(const exp_map *m, kn_rng *rng, double out[3]) {
    int idx = m->trav_cells[rng_int(rng, m->traversable_count)];
    int cx = idx % m->gx;
    int cz = idx / m->gx;
    cell_center(m, cx, cz, &out[0], &out[2]);
    out[1] = m->cell_y[idx];
}

typedef struct {
    double target[3];
    double home[3];
    int phase;          /* mode-specific sub-state (e.g. carry/plant/checkpoint idx/zone idx) */
    int hold_ticks;     /* ticks spent holding zone / planting / hiding / gesturing */
    int target_hold;    /* ticks required to complete current objective step */
    int carried_items;  /* flags/tags/candy/weapon boxes */
    uint32_t attempted;
    uint32_t completed;
} mode_obj_state;

static void select_next_mode_objective(const kn_mode_spec *ms, const exp_map *m,
                                       mode_obj_state *st, kn_rng *rng) {
    st->hold_ticks = 0;
    st->attempted++;
    switch (ms->handler) {
    case KN_OBJ_ZONE_HILL:
    case KN_OBJ_MULTI_DOMINATION: {
        int n = m->objective_count > 0 ? m->objective_count : 1;
        int idx = (st->phase++) % n;
        if (m->objective_count > 0) memcpy(st->target, m->objectives[idx], 3 * sizeof(double));
        else pick_random_traversable(m, rng, st->target);
        st->target_hold = (ms->handler == KN_OBJ_MULTI_DOMINATION) ? 45 : 35;
        break;
    }
    case KN_OBJ_FLAG_CARRY: {
        if ((st->phase & 1) == 0) {
            /* Go fetch enemy/neutral flag */
            int idx = (m->objective_count > 0) ? (rng_int(rng, m->objective_count)) : 0;
            if (m->objective_count > 0) memcpy(st->target, m->objectives[idx], 3 * sizeof(double));
            else pick_random_traversable(m, rng, st->target);
            st->target_hold = 6;
        } else {
            /* Carry back to home base */
            memcpy(st->target, st->home, 3 * sizeof(double));
            st->target_hold = 6;
        }
        break;
    }
    case KN_OBJ_SPEEDRUN_CP: {
        if (m->waypoint_count > 0) {
            int idx = (st->phase++) % m->waypoint_count;
            memcpy(st->target, m->waypoints[idx], 3 * sizeof(double));
        } else {
            pick_random_traversable(m, rng, st->target);
        }
        st->target_hold = 3;
        break;
    }
    case KN_OBJ_HIDE_PROP: {
        /* Seek occluded / perimeter cover spot */
        pick_random_traversable(m, rng, st->target);
        st->target_hold = 30;
        break;
    }
    case KN_OBJ_INFECT_STALK:
    case KN_OBJ_STEALTH_DEDUCTION: {
        /* Hunt or evade across spawn/nav lanes */
        if (m->spawn_count > 0) {
            int idx = rng_int(rng, m->spawn_count);
            memcpy(st->target, m->spawns[idx], 3 * sizeof(double));
        } else {
            pick_random_traversable(m, rng, st->target);
        }
        st->target_hold = 10;
        break;
    }
    case KN_OBJ_SOCIAL_EXPLORE: {
        /* Simon Says compliance spot or Trade plaza booth */
        if (m->objective_count > 0 && (st->phase % 2 == 0)) {
            memcpy(st->target, m->objectives[rng_int(rng, m->objective_count)], 3 * sizeof(double));
        } else {
            pick_random_traversable(m, rng, st->target);
        }
        st->phase++;
        st->target_hold = 18;
        break;
    }
    case KN_OBJ_TAG_DEPOSIT: {
        if (ms->mode_id == 19) {
            /* Kill Confirmed: pick up dropped dog tag directly */
            pick_random_traversable(m, rng, st->target);
            st->target_hold = 4;
        } else if (st->carried_items < 2) {
            /* Deposit / Deposit FFA: collect KR tags first */
            pick_random_traversable(m, rng, st->target);
            st->target_hold = 4;
        } else {
            /* Bank KR tags at active deposit zone */
            if (m->objective_count > 0) memcpy(st->target, m->objectives[0], 3 * sizeof(double));
            else memcpy(st->target, st->home, 3 * sizeof(double));
            st->target_hold = 15;
        }
        break;
    }
    case KN_OBJ_BOMB_DEFUSE: {
        if ((st->phase % 2) == 0) {
            /* Move to Bomb Site A/B */
            int site = (m->objective_count > 0) ? (st->phase / 2) % m->objective_count : 0;
            if (m->objective_count > 0) memcpy(st->target, m->objectives[site], 3 * sizeof(double));
            else pick_random_traversable(m, rng, st->target);
            st->target_hold = 30; /* plant/defuse hold */
        } else {
            /* Post-plant guard / rotate */
            pick_random_traversable(m, rng, st->target);
            st->target_hold = 15;
        }
        break;
    }
    case KN_OBJ_CANDY_HEIST: {
        if (st->carried_items < 2) {
            /* Knock lit door (spawn/waypoint) for candy */
            if (m->spawn_count > 0) {
                memcpy(st->target, m->spawns[rng_int(rng, m->spawn_count)], 3 * sizeof(double));
            } else {
                pick_random_traversable(m, rng, st->target);
            }
            st->target_hold = 8;
        } else {
            /* Bank candy at central Cauldron */
            if (m->objective_count > 0) memcpy(st->target, m->objectives[0], 3 * sizeof(double));
            else memcpy(st->target, st->home, 3 * sizeof(double));
            st->target_hold = 12;
        }
        break;
    }
    case KN_OBJ_SURVIVAL_PICKUP:
    case KN_OBJ_WEAPON_CYCLE:
    case KN_OBJ_PVE_BOSS_WAVE:
    case KN_OBJ_DEATHMATCH:
    default: {
        if (m->waypoint_count > 0 && rng_f01(rng) < 0.5) {
            memcpy(st->target, m->waypoints[rng_int(rng, m->waypoint_count)], 3 * sizeof(double));
        } else {
            pick_random_traversable(m, rng, st->target);
        }
        st->target_hold = 8;
        break;
    }
    }
}

/* Run multi-episode C11 exploration simulation for one mode */
static void run_mode_exploration(const kn_mode_spec *ms, const exp_map *m,
                                 uint32_t episodes, uint32_t ticks_per_ep,
                                 FILE *krdemo_fp, gzFile jsonl_gz,
                                 kn_mode_eval_result *res) {
    memset(res, 0, sizeof(*res));
    res->mode_id = ms->mode_id;
    snprintf(res->mode_key, sizeof(res->mode_key), "%s", ms->key);
    snprintf(res->display_name, sizeof(res->display_name), "%s", ms->display_name);
    snprintf(res->category, sizeof(res->category), "%s",
             ms->category == KN_CAT_COMPETITIVE ? "competitive" : "non_competitive");
    snprintf(res->map_slug, sizeof(res->map_slug), "%s", m->slug);
    res->episodes = episodes;
    res->traversable_cells = (uint32_t)m->traversable_count;

    uint8_t union_vis[KN_EXP_MAX_GRID * KN_EXP_MAX_GRID];
    memset(union_vis, 0, sizeof(union_vis));
    double cov_sum = 0.0;

    frontier_set *frontier = (frontier_set *)malloc(sizeof(frontier_set));
    if (!frontier) return;
    float *krdemo_buf = NULL;
    size_t krdemo_buf_len = 0;
    if (krdemo_fp) {
        krdemo_buf = (float *)malloc((size_t)KN_EXP_KRDEMO_BATCH * KN_FRAME_FLOATS * sizeof(float));
        if (!krdemo_buf) {
            free(frontier);
            return;
        }
    }

    const double dt = 1.0 / 30.0; /* 30 Hz authoritative tick */

    for (uint32_t ep = 0; ep < episodes; ++ep) {
        kn_rng rng;
        rng.s = 0x517cc1b727220a95ULL ^ ((uint64_t)ms->mode_id << 32) ^
                ((uint64_t)m->map_index << 16) ^ (uint64_t)(ep + 1);

        /* Randomized epsilon / spawn / route schedule */
        double epsilon = 0.18 + 0.24 * rng_f01(&rng);
        int route_mode = (int)(ep % 3); /* 0=frontier-heavy, 1=objective-heavy, 2=interleaved */
        int spawn_idx = (m->spawn_count > 0) ? rng_int(&rng, m->spawn_count) : 0;

        double pos[3], vel[3] = {0, 0, 0};
        if (m->spawn_count > 0) {
            memcpy(pos, m->spawns[spawn_idx], sizeof(pos));
        } else {
            pick_random_traversable(m, &rng, pos);
        }
        double yaw = rng_f01(&rng) * 2.0 * KN_PI - KN_PI;
        double pitch = 0.0;
        double strafe_phase = 0.0;

        uint8_t ep_vis[KN_EXP_MAX_GRID * KN_EXP_MAX_GRID];
        memset(ep_vis, 0, sizeof(ep_vis));
        frontier_reset(frontier);
        uint32_t ep_vis_cnt = 0;

        mode_obj_state obj;
        memset(&obj, 0, sizeof(obj));
        memcpy(obj.home, pos, sizeof(pos));
        select_next_mode_objective(ms, m, &obj, &rng);

        double nav_goal[3];
        memcpy(nav_goal, obj.target, sizeof(nav_goal));
        bool pursuing_frontier = (route_mode == 0);
        if (pursuing_frontier) {
            pick_frontier_cell(m, ep_vis, frontier, pos[0], pos[2], &rng, nav_goal);
        }
        int stuck_ticks = 0;
        int retarget_cd = 0;

        char match_id[64];
        snprintf(match_id, sizeof(match_id), "exp_m%02u_%s_ep%u", ms->mode_id, m->slug, ep);

        for (uint32_t t = 0; t < ticks_per_ep; ++t) {
            /* Mark current cell visited */
            int cx, cz;
            if (world_to_cell(m, pos[0], pos[2], &cx, &cz)) {
                int cidx = cz * m->gx + cx;
                if (m->traversable[cidx]) {
                    if (!ep_vis[cidx]) {
                        frontier_mark_visited(m, ep_vis, frontier, cidx);
                        ep_vis_cnt++;
                    }
                    union_vis[cidx] = 1;
                }
            }

            /* Decide between frontier exploration and mode objective */
            double dist_goal = hypot(nav_goal[0] - pos[0], nav_goal[2] - pos[2]);
            double dist_obj = hypot(obj.target[0] - pos[0], obj.target[2] - pos[2]);

            if (!pursuing_frontier && dist_obj < 26.0) {
                obj.hold_ticks++;
                if (obj.hold_ticks >= obj.target_hold) {
                    obj.completed++;
                    if (ms->handler == KN_OBJ_FLAG_CARRY) {
                        obj.phase++;
                    } else if (ms->handler == KN_OBJ_TAG_DEPOSIT && ms->mode_id != 19) {
                        if (obj.carried_items < 2) obj.carried_items++;
                        else obj.carried_items = 0;
                    } else if (ms->handler == KN_OBJ_CANDY_HEIST) {
                        if (obj.carried_items < 2) obj.carried_items++;
                        else obj.carried_items = 0;
                    } else if (ms->handler == KN_OBJ_BOMB_DEFUSE) {
                        obj.phase++;
                    }
                    select_next_mode_objective(ms, m, &obj, &rng);
                    /* After completing an objective, explore frontier with probability epsilon */
                    if (rng_f01(&rng) < epsilon + (route_mode == 0 ? 0.25 : 0.0)) {
                        pursuing_frontier = true;
                        pick_frontier_cell(m, ep_vis, frontier, pos[0], pos[2], &rng, nav_goal);
                    } else {
                        pursuing_frontier = false;
                        memcpy(nav_goal, obj.target, sizeof(nav_goal));
                    }
                    retarget_cd = 25;
                }
            } else if ((pursuing_frontier && dist_goal < 22.0) || stuck_ticks > 18 || retarget_cd <= 0) {
                if (stuck_ticks > 18) {
                    /* Random waypoint escape */
                    pick_random_traversable(m, &rng, nav_goal);
                    pursuing_frontier = true;
                    stuck_ticks = 0;
                    retarget_cd = 35;
                } else if (rng_f01(&rng) < (route_mode == 1 ? epsilon * 0.6 : epsilon + 0.25)) {
                    pick_frontier_cell(m, ep_vis, frontier, pos[0], pos[2], &rng, nav_goal);
                    pursuing_frontier = true;
                    retarget_cd = 45;
                } else {
                    memcpy(nav_goal, obj.target, sizeof(nav_goal));
                    pursuing_frontier = false;
                    retarget_cd = 60;
                }
            }
            retarget_cd--;

            /* Steer toward nav_goal with obstacle avoidance */
            double dx = nav_goal[0] - pos[0];
            double dz = nav_goal[2] - pos[2];
            double desired_yaw = atan2(dx, dz);
            double dyaw_err = kn_wrap_pi(desired_yaw - yaw);
            double max_turn = 0.28;
            double dyaw = dyaw_err;
            if (dyaw > max_turn) dyaw = max_turn;
            if (dyaw < -max_turn) dyaw = -max_turn;
            yaw = kn_wrap_pi(yaw + dyaw);
            pitch = 0.04 * sin((double)t * 0.07);

            /* Speed depends on mode (Parkour/Race/Kranked faster; Hide/Classic slower) */
            double base_speed = 95.0;
            if (ms->mode_id == 4 || ms->mode_id == 7 || ms->mode_id == 27) base_speed = 128.0;
            else if (ms->mode_id == 5 || ms->mode_id == 13 || ms->mode_id == 20) base_speed = 78.0;
            else if (ms->mode_id == 9 || ms->mode_id == 18) base_speed = 68.0;

            double step_x = sin(yaw) * base_speed * dt;
            double step_z = cos(yaw) * base_speed * dt;
            double nx = pos[0] + step_x;
            double nz = pos[2] + step_z;

            bool moved = false;
            if (nx > m->bounds_min[0] + 6.0 && nx < m->bounds_max[0] - 6.0 &&
                nz > m->bounds_min[2] + 6.0 && nz < m->bounds_max[2] - 6.0 &&
                !map_blocked_wall(m, nx, pos[1], nz, 3.0)) {
                pos[0] = nx;
                pos[2] = nz;
                vel[0] = step_x / dt;
                vel[2] = step_z / dt;
                moved = true;
            } else {
                /* Try sliding along +60 deg or -60 deg tangent */
                for (int sgn = -1; sgn <= 1; sgn += 2) {
                    double alt_yaw = kn_wrap_pi(yaw + (double)sgn * 1.05);
                    double ax = pos[0] + sin(alt_yaw) * base_speed * dt;
                    double az = pos[2] + cos(alt_yaw) * base_speed * dt;
                    if (ax > m->bounds_min[0] + 6.0 && ax < m->bounds_max[0] - 6.0 &&
                        az > m->bounds_min[2] + 6.0 && az < m->bounds_max[2] - 6.0 &&
                        !map_blocked_wall(m, ax, pos[1], az, 3.0)) {
                        double prev_x = pos[0];
                        double prev_z = pos[2];
                        pos[0] = ax;
                        pos[2] = az;
                        vel[0] = (ax - prev_x) / dt;
                        vel[2] = (az - prev_z) / dt;
                        yaw = alt_yaw;
                        moved = true;
                        break;
                    }
                }
            }
            if (!moved) {
                vel[0] = 0.0;
                vel[2] = 0.0;
                stuck_ticks++;
                yaw = kn_wrap_pi(yaw + 1.4);
            } else {
                stuck_ticks = 0;
            }

            /* Update height from grid cell */
            if (world_to_cell(m, pos[0], pos[2], &cx, &cz)) {
                int cidx = cz * m->gx + cx;
                if (m->traversable[cidx]) pos[1] = m->cell_y[cidx];
            }

            bool do_jump = ms->allow_sliding && ((t % 18) == 0);
            bool do_crouch = ms->allow_sliding && ((t % 18) == 14);
            bool do_interact = (!pursuing_frontier && dist_obj < 26.0 &&
                                (ms->handler == KN_OBJ_BOMB_DEFUSE || ms->handler == KN_OBJ_CANDY_HEIST ||
                                 ms->handler == KN_OBJ_SOCIAL_EXPLORE));
            int input_mask = 0x0001; /* W forward */
            if (do_jump) input_mask |= 0x0010;
            if (do_crouch) input_mask |= 0x0020;

            double rays[8];
            compute_8_rays(m, pos[0], pos[1], pos[2], yaw, rays);
            strafe_phase += dt * KN_STRAFE_PHASE_RATE;

            /* Build canonical 48-dim obs + 14-dim act KRDEMO1 frame */
            kn_feature_input fin;
            memset(&fin, 0, sizeof(fin));
            memcpy(fin.self_pos, pos, sizeof(pos));
            memcpy(fin.self_vel, vel, sizeof(vel));
            fin.self_speed = hypot(vel[0], vel[2]);
            fin.has_self_speed = true;
            fin.on_ground = !do_jump;
            fin.crouching = do_crouch;
            fin.can_slide = ms->allow_sliding;
            fin.ammo_ratio = ms->allow_weapons ? 1.0 : 0.0;
            fin.hp_ratio = 1.0;
            fin.yaw = yaw;
            fin.pitch = pitch;
            fin.enemy_dist = 100.0;
            fin.enemy_hp_ratio = 1.0;
            memcpy(fin.rays_8, rays, sizeof(rays));
            fin.weapon_range = 100.0;
            fin.arc_clearance = rays[0] < rays[1] ? rays[0] : rays[1];
            fin.goal_dist = dist_goal;
            fin.goal_yaw_err = dyaw_err;
            fin.stuck_ratio = (double)stuck_ticks / 20.0;
            fin.behavior_code = pursuing_frontier ? 0.25 : 0.75;
            fin.strafe_phase = strafe_phase;

            float frame[KN_FRAME_FLOATS];
            kn_build_feature_vector(&fin, frame);
            float *act = frame + KN_OBS_DIM;
            memset(act, 0, KN_ACT_DIM * sizeof(float));
            act[0] = 1.0f;
            act[2] = do_jump ? 1.0f : 0.0f;
            act[3] = do_crouch ? 1.0f : 0.0f;
            act[5] = (float)(dyaw / 0.35);
            act[9] = do_interact ? 1.0f : 0.0f; /* KRBOT2 interact channel */

            if (krdemo_fp && krdemo_buf) {
                memcpy(krdemo_buf + krdemo_buf_len * KN_FRAME_FLOATS,
                       frame, KN_FRAME_FLOATS * sizeof(float));
                krdemo_buf_len++;
                res->samples++;
                if (krdemo_buf_len == KN_EXP_KRDEMO_BATCH) {
                    (void)fwrite(krdemo_buf, sizeof(float),
                                 krdemo_buf_len * KN_FRAME_FLOATS, krdemo_fp);
                    krdemo_buf_len = 0;
                }
            }

            /* Emit c11_krunker_v3-compatible JSONL row (every 2nd tick to keep gzip compact) */
            if (jsonl_gz && (t % 2 == 0)) {
                gzprintf(jsonl_gz,
                         "{\"ev\":\"state\",\"schema\":\"c11_krunker_v3\",\"source\":\"c11_kn_explore\","
                         "\"match_id\":\"%s\",\"round_id\":\"r0\",\"map_name\":\"%s\","
                         "\"mode_id\":%u,\"mode_key\":\"%s\",\"player_id\":1,\"tick\":%u,\"input_seq\":%u,"
                         "\"client_dt_ms\":33.33,\"pos\":[%.2f,%.2f,%.2f],\"vel\":[%.2f,%.2f,%.2f],"
                         "\"yaw\":%.4f,\"pitch\":%.4f,\"hp\":100,\"input_mask\":%d,\"on_ground\":%d,"
                         "\"rays_8\":[%.3f,%.3f,%.3f,%.3f,%.3f,%.3f,%.3f,%.3f],"
                         "\"obj_dist\":%.2f,\"obj_completed\":%u}\n",
                         match_id, m->slug, ms->mode_id, ms->key, t, t,
                         pos[0], pos[1], pos[2], vel[0], vel[1], vel[2],
                         yaw, pitch, input_mask, do_jump ? 0 : 1,
                         rays[0], rays[1], rays[2], rays[3], rays[4], rays[5], rays[6], rays[7],
                         dist_obj, obj.completed);
                res->rows++;
            }
        }

        double ep_cov = m->traversable_count > 0
                            ? (100.0 * (double)ep_vis_cnt / (double)m->traversable_count)
                            : 0.0;
        cov_sum += ep_cov;
        res->obj_completed += obj.completed;
        res->obj_attempted += obj.attempted;
    }

    if (krdemo_fp && krdemo_buf && krdemo_buf_len > 0) {
        (void)fwrite(krdemo_buf, sizeof(float),
                     krdemo_buf_len * KN_FRAME_FLOATS, krdemo_fp);
        krdemo_buf_len = 0;
    }
    free(krdemo_buf);
    free(frontier);

    uint32_t ucnt = 0;
    for (int i = 0; i < m->gx * m->gz; ++i) {
        if (union_vis[i]) ucnt++;
    }
    res->visited_cells_union = ucnt;
    res->mean_coverage_pct = episodes > 0 ? (cov_sum / (double)episodes) : 0.0;
    res->union_coverage_pct = m->traversable_count > 0
                                  ? (100.0 * (double)ucnt / (double)m->traversable_count)
                                  : 0.0;
    res->obj_completion_pct = res->obj_attempted > 0
                                  ? (100.0 * (double)res->obj_completed / (double)res->obj_attempted)
                                  : 0.0;
}

int main(int argc, char **argv) {
    const char *geom_dir = "/var/tmp/krunk-data/map_geometry";
    const char *out_dir = "/var/tmp/krunk-data/spectate_explore";
    const char *published_krdemo = "explore_all38_modes_20261225.krdemo";
    const char *published_jsonl = "explore_all38_modes_20261225.jsonl.gz";
    uint32_t episodes = 4;
    uint32_t ticks_per_ep = 600;

    for (int i = 1; i < argc; ++i) {
        if (strcmp(argv[i], "--geom-dir") == 0 && i + 1 < argc) geom_dir = argv[++i];
        else if (strcmp(argv[i], "--out-dir") == 0 && i + 1 < argc) out_dir = argv[++i];
        else if (strcmp(argv[i], "--episodes") == 0 && i + 1 < argc) episodes = (uint32_t)strtoul(argv[++i], NULL, 10);
        else if (strcmp(argv[i], "--ticks") == 0 && i + 1 < argc) ticks_per_ep = (uint32_t)strtoul(argv[++i], NULL, 10);
    }

    mkdir(out_dir, 0755);

    /* Load all 7 real maps */
    exp_map *maps = (exp_map *)calloc(KN_EXP_NUM_MAPS, sizeof(exp_map));
    if (!maps) return 1;
    for (int i = 0; i < KN_EXP_NUM_MAPS; ++i) {
        if (!load_exp_map(geom_dir, KN_MAP_SLUGS[i], &maps[i])) {
            fprintf(stderr, "kn_explore: failed to load map %s from %s\n", KN_MAP_SLUGS[i], geom_dir);
            free(maps);
            return 1;
        }
    }

    char krdemo_path[512], jsonl_path[512], manifest_path[512];
    snprintf(krdemo_path, sizeof(krdemo_path), "%s/%s", out_dir, published_krdemo);
    snprintf(jsonl_path, sizeof(jsonl_path), "%s/%s", out_dir, published_jsonl);
    snprintf(manifest_path, sizeof(manifest_path), "%s/mode_dataset_manifest.json", out_dir);

    FILE *kfp = fopen(krdemo_path, "wb");
    if (!kfp) {
        fprintf(stderr, "kn_explore: cannot open %s\n", krdemo_path);
        free(maps);
        return 1;
    }
    fwrite("KRDEMO1\0", 1, 8, kfp);

    gzFile jgz = gzopen(jsonl_path, "wb6");
    if (!jgz) {
        fclose(kfp);
        free(maps);
        fprintf(stderr, "kn_explore: cannot open %s\n", jsonl_path);
        return 1;
    }

    kn_mode_eval_result results[KN_NUM_MODES];
    uint64_t total_samples = 0, total_rows = 0;
    double mean_cov_all = 0.0, union_cov_all = 0.0, mean_obj_all = 0.0;
    uint32_t noncomp_count = 0, comp_count = 0;
    double noncomp_cov = 0.0, noncomp_obj = 0.0;

    for (uint32_t m_i = 0; m_i < KN_NUM_MODES; ++m_i) {
        const kn_mode_spec *ms = &KN_MODES[m_i];
        const exp_map *mp = &maps[ms->default_map_index % KN_EXP_NUM_MAPS];
        run_mode_exploration(ms, mp, episodes, ticks_per_ep, kfp, jgz, &results[m_i]);
        total_samples += results[m_i].samples;
        total_rows += results[m_i].rows;
        mean_cov_all += results[m_i].mean_coverage_pct;
        union_cov_all += results[m_i].union_coverage_pct;
        mean_obj_all += results[m_i].obj_completion_pct;
        if (ms->category == KN_CAT_NON_COMPETITIVE) {
            noncomp_count++;
            noncomp_cov += results[m_i].union_coverage_pct;
            noncomp_obj += results[m_i].obj_completion_pct;
        } else {
            comp_count++;
        }
    }

    fclose(kfp);
    gzclose(jgz);

    struct stat st_kr = {0}, st_jl = {0};
    stat(krdemo_path, &st_kr);
    stat(jsonl_path, &st_jl);
    char sha_kr[65] = {0}, sha_jl[65] = {0};
    kn_sha256_file(krdemo_path, sha_kr);
    kn_sha256_file(jsonl_path, sha_jl);

    char utc[32];
    kn_now_utc(utc);

    FILE *mfp = fopen(manifest_path, "wb");
    if (!mfp) {
        free(maps);
        return 1;
    }
    fprintf(mfp,
            "{\n"
            "  \"schema\": \"kn_mode_dataset_manifest_v1\",\n"
            "  \"generated_utc\": \"%s\",\n"
            "  \"mode_id_sources\": [\n"
            "    \"/home/dev/src/KrunkNative/shared/include/modes.h\",\n"
            "    \"/home/dev/src/KrunkNative/shared/src/modes/modes.c\",\n"
            "    \"/home/dev/src/krunkbots/docs/modes_matrix.md\",\n"
            "    \"/var/tmp/krunk-data/gamelist_now.json\"\n"
            "  ],\n"
            "  \"num_modes\": %u,\n"
            "  \"competitive_modes\": %u,\n"
            "  \"non_competitive_modes\": %u,\n"
            "  \"episodes_per_mode\": %u,\n"
            "  \"ticks_per_episode\": %u,\n"
            "  \"total_krdemo_samples\": %llu,\n"
            "  \"total_jsonl_rows\": %llu,\n"
            "  \"published_krdemo\": {\n"
            "    \"file\": \"%s\",\n"
            "    \"url\": \"https://krunkbots.int.eli.gift/data/%s\",\n"
            "    \"bytes\": %lld,\n"
            "    \"sha256\": \"%s\"\n"
            "  },\n"
            "  \"published_jsonl_gz\": {\n"
            "    \"file\": \"%s\",\n"
            "    \"url\": \"https://krunkbots.int.eli.gift/data/%s\",\n"
            "    \"bytes\": %lld,\n"
            "    \"sha256\": \"%s\"\n"
            "  },\n"
            "  \"summary\": {\n"
            "    \"all_modes_mean_ep_coverage_pct\": %.2f,\n"
            "    \"all_modes_union_coverage_pct\": %.2f,\n"
            "    \"all_modes_obj_completion_pct\": %.2f,\n"
            "    \"non_competitive_union_coverage_pct\": %.2f,\n"
            "    \"non_competitive_obj_completion_pct\": %.2f\n"
            "  },\n"
            "  \"modes\": [\n",
            utc, KN_NUM_MODES, comp_count, noncomp_count, episodes, ticks_per_ep,
            (unsigned long long)total_samples, (unsigned long long)total_rows,
            published_krdemo, published_krdemo, (long long)st_kr.st_size, sha_kr,
            published_jsonl, published_jsonl, (long long)st_jl.st_size, sha_jl,
            mean_cov_all / (double)KN_NUM_MODES,
            union_cov_all / (double)KN_NUM_MODES,
            mean_obj_all / (double)KN_NUM_MODES,
            noncomp_count ? (noncomp_cov / (double)noncomp_count) : 0.0,
            noncomp_count ? (noncomp_obj / (double)noncomp_count) : 0.0);

    for (uint32_t i = 0; i < KN_NUM_MODES; ++i) {
        const kn_mode_eval_result *r = &results[i];
        fprintf(mfp,
                "    {\"mode\":\"%s\",\"display_name\":\"%s\",\"mode_id\":%u,\"category\":\"%s\","
                "\"map\":\"%s\",\"episodes\":%u,\"samples\":%u,\"rows\":%u,"
                "\"traversable_cells\":%u,\"visited_cells\":%u,"
                "\"map_coverage_pct\":%.2f,\"mean_ep_coverage_pct\":%.2f,"
                "\"obj_completion_pct\":%.2f,\"obj_completed\":%u,\"obj_attempted\":%u,"
                "\"published_file\":\"%s\"}%s\n",
                r->mode_key, r->display_name, r->mode_id, r->category,
                r->map_slug, r->episodes, r->samples, r->rows,
                r->traversable_cells, r->visited_cells_union,
                r->union_coverage_pct, r->mean_coverage_pct,
                r->obj_completion_pct, r->obj_completed, r->obj_attempted,
                published_krdemo, (i + 1 < KN_NUM_MODES) ? "," : "");
    }
    fprintf(mfp, "  ]\n}\n");
    fclose(mfp);

    printf("kn_explore: 38 modes complete | krdemo=%lld B (%llu frames, sha256=%s) | jsonl.gz=%lld B (%llu rows, sha256=%s) | union_cov=%.2f%% | obj_comp=%.2f%%\n",
           (long long)st_kr.st_size, (unsigned long long)total_samples, sha_kr,
           (long long)st_jl.st_size, (unsigned long long)total_rows, sha_jl,
           union_cov_all / (double)KN_NUM_MODES,
           mean_obj_all / (double)KN_NUM_MODES);

    for (int i = 0; i < KN_EXP_NUM_MAPS; ++i) free_exp_map(&maps[i]);
    free(maps);
    return 0;
}
