/*
 * kn_map_los.c - map geometry + line of sight for the krunker.io bot policy.
 *
 * The official Krunker map JSONs live at
 *   <assets>/maps/official/<NN>_<slug>.json   (KrunkNative/assets/maps/official)
 * The layout matches KrunkRust/engine/kr-assets/src/map_loader.rs:
 *   "objects": [ { "p": [x,y,z], "s": [sx,sy,sz] | "si": index, "t": type,
 *                  "i": prefab, "l": no_col, "r": [rx,ry,rz] } ]
 *   "xyz": [ ... ]  the shared size pool: s = [xyz[si*3], xyz[si*3+1], xyz[si*3+2]]
 *
 * This module turns that into a flat list of axis aligned boxes and answers:
 *   - is the segment from A to B blocked?   (line of sight)
 *   - how far can we see along a direction? (the 8 ray features)
 *
 * Pure C11, no dependencies beyond libm.
 */

#include "kn_map_los.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/*
 * Prefab ids that are NOT solid.
 * The list mirrors KrunkRust/engine/kr-assets/src/map_loader.rs
 * prefab_is_non_solid() exactly; the ids come from
 * KrunkNative/shared/include/shared.h via kr-assets' PREFAB_* constants.
 */
static int prefab_non_solid(unsigned int id) {
    switch (id) {
        case 3:   /* ladder */
        case 4:   /* plane */
        case 5:   /* spawn point */
        case 6:   /* camera position */
        case 10:  /* score zone */
        case 11:  /* billboard */
        case 12:  /* death zone */
        case 13:  /* particles */
        case 14:  /* objective */
        case 18:  /* grass */
        case 23:  /* flag */
        case 25:  /* check point */
        case 26:  /* weapon pickup */
        case 27:  /* teleporter */
        case 29:  /* trigger */
        case 30:  /* sign */
        case 32:  /* light cone */
        case 33:  /* camera */
        case 34:  /* sphere */
        case 35:  /* placeholder */
        case 38:  /* liquid */
        case 39:  /* sound emitter */
        case 41:  /* bot path node */
        case 42:  /* premium zone */
        case 43:  /* verified zone */
        case 45:  /* bomb site */
        case 47:  /* team zone */
        case 52:  /* showcase */
        case 53:  /* point light */
        case 55:  /* ai spawner */
        case 63:  /* light bar */
        case 64:  /* path node */
        case 65:  /* directional light */
        case 66:  /* rect area light */
        case 67:  /* spot light */
        case 68:  /* prize wheel */
        case 69:  /* kr zone */
        case 70:  /* no pvp zone */
        case 71:  /* pvp zone */
        case 72:  /* leaderboard */
        case 75:  /* partner zone */
        case 76:  /* sprite */
        case 77:  /* domination zone */
        case 79:  /* environment zone */
        case 80:  /* kpd zone */
        case 82:  /* server node */
        case 89:  /* spray */
        case 93:  /* ai redirection */
        case 95:  /* bot spawner */
        case 96:  /* map anchor */
        case 98:  /* entity */
        case 99:  /* collision mesh */
            return 1;
        default:
            return 0;
    }
}

/* ------------------------------------------------------------------ */
/* A tiny JSON scanner: enough for the map files, nothing more.        */
/* ------------------------------------------------------------------ */

static const char *json_skip_ws(const char *p) {
    while (*p == ' ' || *p == '\t' || *p == '\n' || *p == '\r') p++;
    return p;
}

/* Read a number at *p, advancing p. Returns 0 when there is no number. */
static int json_number(const char **p, double *out) {
    const char *s = json_skip_ws(*p);
    char *end = NULL;
    double v = strtod(s, &end);
    if (end == s) return 0;
    *out = v;
    *p = end;
    return 1;
}

/*
 * Find the key "key" inside the object starting at obj (which points at '{').
 * Returns a pointer to the value, or NULL when the key is absent.
 */
static const char *json_find_key(const char *obj, const char *key) {
    size_t klen = strlen(key);
    const char *p = obj;
    if (*p != '{') return NULL;
    p++;
    for (;;) {
        p = json_skip_ws(p);
        if (*p == '}' || *p == '\0') return NULL;
        if (*p == '"') {
            const char *ks = ++p;
            while (*p && *p != '"') {
                if (*p == '\\') p++;
                p++;
            }
            size_t len = (size_t)(p - ks);
            if (*p == '"') p++;
            p = json_skip_ws(p);
            if (*p != ':') return NULL;
            p++;
            p = json_skip_ws(p);
            if (len == klen && memcmp(ks, key, klen) == 0) return p;
            /* Skip the value. */
            if (*p == '"') {
                p++;
                while (*p && *p != '"') {
                    if (*p == '\\') p++;
                    p++;
                }
                if (*p == '"') p++;
            } else if (*p == '{' || *p == '[') {
                int depth = 0;
                while (*p) {
                    if (*p == '"') {
                        p++;
                        while (*p && *p != '"') {
                            if (*p == '\\') p++;
                            p++;
                        }
                        if (*p == '"') p++;
                        continue;
                    }
                    if (*p == '{' || *p == '[') depth++;
                    else if (*p == '}' || *p == ']') {
                        depth--;
                        if (depth == 0) {
                            p++;
                            break;
                        }
                    }
                    p++;
                }
            } else {
                while (*p && *p != ',' && *p != '}' && *p != ']') p++;
            }
            p = json_skip_ws(p);
            if (*p == ',') p++;
            continue;
        }
        return NULL;
    }
}

/* Read an array of numbers. Returns the count, or -1. */
static int json_number_array(const char *arr, double *out, int max) {
    const char *p = json_skip_ws(arr);
    if (*p != '[') return -1;
    p++;
    int n = 0;
    for (;;) {
        p = json_skip_ws(p);
        if (*p == ']' || *p == '\0') break;
        double v = 0.0;
        if (!json_number(&p, &v)) break;
        if (n < max) out[n] = v;
        n++;
        p = json_skip_ws(p);
        if (*p == ',') {
            p++;
            continue;
        }
        if (*p == ']') break;
    }
    return n;
}

/* ------------------------------------------------------------------ */
/* Map loading                                                        */
/* ------------------------------------------------------------------ */

/* Read the whole file. Returns NULL on failure. */
static char *read_file(const char *path) {
    FILE *f = fopen(path, "rb");
    if (!f) return NULL;
    if (fseek(f, 0, SEEK_END) != 0) {
        fclose(f);
        return NULL;
    }
    long len = ftell(f);
    if (len < 0) {
        fclose(f);
        return NULL;
    }
    rewind(f);
    char *buf = (char *)malloc((size_t)len + 1);
    if (!buf) {
        fclose(f);
        return NULL;
    }
    size_t got = fread(buf, 1, (size_t)len, f);
    fclose(f);
    buf[got] = '\0';
    return buf;
}

/* Extract the "xyz" size pool. Returns the count. */
static int load_size_pool(const char *json, double **out_pool) {
    *out_pool = NULL;
    const char *p = json_find_key(json, "xyz");
    if (!p) return 0;
    if (*p != '[') return 0;
    int n = json_number_array(p, NULL, 0);
    if (n <= 0) return 0;
    double *pool = (double *)malloc(sizeof(double) * (size_t)n);
    if (!pool) return 0;
    json_number_array(p, pool, n);
    *out_pool = pool;
    return n;
}

/* Extract one object's box. Returns 1 on success. */
static int load_object_box(const char *obj, const double *pool, int pool_n, kn_map_box_t *out) {
    double p3[3] = {0, 0, 0};
    const char *q = json_find_key(obj, "p");
    if (!q || json_number_array(q, p3, 3) < 3) return 0;

    double s3[3] = {0, 0, 0};
    int have_size = 0;
    const char *qs = json_find_key(obj, "s");
    if (qs && json_number_array(qs, s3, 3) >= 3) {
        have_size = 1;
    } else {
        const char *qsi = json_find_key(obj, "si");
        double si = -1.0;
        if (qsi && json_number(&qsi, &si)) {
            int idx = (int)si;
            if (idx >= 0 && pool && (idx * 3 + 2) < pool_n) {
                s3[0] = pool[idx * 3 + 0];
                s3[1] = pool[idx * 3 + 1];
                s3[2] = pool[idx * 3 + 2];
                have_size = 1;
            }
        }
    }
    if (!have_size) return 0;
    if (fabs(s3[0]) < 1e-4 || fabs(s3[1]) < 1e-4 || fabs(s3[2]) < 1e-4) return 0;

    /* The prefab id: "i" then "id", default cube (0). The Rust reference
     * (kr-assets/src/map_loader.rs parse_prefab_id) only falls through to
     * "id" when "i" is NOT truthy, and only accepts a truthy "i". */
    unsigned int prefab = 0;
    const char *qi = json_find_key(obj, "i");
    int i_truthy = 0;
    if (qi) {
        const char *v = json_skip_ws(qi);
        if (*v == 't' || *v == 'T') i_truthy = 1;
        else {
            double d = 0.0;
            if (json_number(&v, &d) && d != 0.0) i_truthy = 1;
        }
    }
    if (i_truthy) {
        double v = 0.0;
        if (json_number(&qi, &v)) prefab = (unsigned int)v;
    } else {
        const char *qid = json_find_key(obj, "id");
        if (qid) {
            const char *v = json_skip_ws(qid);
            int truthy = 0;
            if (*v == 't' || *v == 'T') truthy = 1;
            else {
                double d = 0.0;
                if (json_number(&v, &d) && d != 0.0) truthy = 1;
            }
            if (truthy) {
                double v = 0.0;
                if (json_number(&qid, &v)) prefab = (unsigned int)v;
            }
        }
    }
    if (prefab_non_solid(prefab)) return 0;

    /*
     * A ramp (prefab 9) is a walkable SURFACE, not a collider: the Rust
     * server keeps ramps in a separate list (SpatialWorld::ramps) and they
     * never enter the collider set, so they never block line of sight or a
     * hitscan ray. The Rust loader builds a MapRamp for them instead of a
     * MapBox (kr-assets/src/map_loader.rs:980).
     */
    if (prefab == 9) return 0;

    /* "l" / "col" mark a non-collidable object. */
    const char *ql = json_find_key(obj, "l");
    if (ql) {
        const char *v = json_skip_ws(ql);
        if (*v == 't' || *v == 'T') return 0; /* true */
        double d = 0.0;
        if (json_number(&v, &d) && d != 0.0) return 0;
    }
    const char *qc = json_find_key(obj, "col");
    if (qc) {
        const char *v = json_skip_ws(qc);
        if (*v == 't' || *v == 'T') return 0;
        double d = 0.0;
        if (json_number(&v, &d) && d != 0.0) return 0;
    }

    /* The rotation: "r": [rx, ry, rz] in radians. */
    double rot[3] = {0.0, 0.0, 0.0};
    const char *qr = json_find_key(obj, "r");
    if (qr) {
        double r3[3] = {0.0, 0.0, 0.0};
        if (json_number_array(qr, r3, 3) >= 1) {
            rot[0] = r3[0];
            rot[1] = r3[1];
            rot[2] = r3[2];
        }
    }

    /*
     * The Rust pipeline stores the map geometry in f32 (glam::Vec3 in
     * kr-assets/src/map_loader.rs), so the box bounds are f32 values widened
     * to f64. Matching that exactly keeps the collider centres and half
     * extents bit-identical to the server's.
     */
    float p3f[3];
    for (int k = 0; k < 3; k++) p3f[k] = (float)p3[k];
    float s3f[3];
    for (int k = 0; k < 3; k++) s3f[k] = (float)s3[k];

    double sx = fabs((double)s3f[0]);
    double sy = fabs((double)s3f[1]);
    double sz = fabs((double)s3f[2]);

    out->min_x = (double)(p3f[0] - (float)(sx * 0.5));
    out->max_x = (double)(p3f[0] + (float)(sx * 0.5));
    out->min_y = (double)p3f[1];
    out->max_y = (double)(p3f[1] + (float)sy);
    out->min_z = (double)(p3f[2] - (float)(sz * 0.5));
    out->max_z = (double)(p3f[2] + (float)(sz * 0.5));
    out->rot[0] = (double)(float)rot[0];
    out->rot[1] = (double)(float)rot[1];
    out->rot[2] = (double)(float)rot[2];

    /*
     * A cylinder (prefab 48) is stored as a box, but the Rust server builds it
     * as a collider whose X and Z half extents are BOTH the smaller of the two
     * (kr-server/src/sim.rs:594-601), so the box is square in plan view.
     */
    out->is_cylinder = (prefab == 48);
    if (out->is_cylinder) {
        double rad = (sx < sz ? sx : sz) * 0.5;
        double cx = 0.5 * (out->min_x + out->max_x);
        double cz = 0.5 * (out->min_z + out->max_z);
        out->min_x = cx - rad;
        out->max_x = cx + rad;
        out->min_z = cz - rad;
        out->max_z = cz + rad;
    }
    return 1;
}

/* ------------------------------------------------------------------ */
/* Flat BVH + precomputed collider cache                              */
/* ------------------------------------------------------------------ */

typedef struct {
    double lo[3];
    double hi[3];
    double center[3];
    double half[3];
    double rm[3][3];
    int has_rot;
} kn_bvh_prim_t;

typedef struct {
    double lo[3];
    double hi[3];
    int left;   /* for internal: left child node; for leaf: start index in prim_order */
    int right;  /* for internal: right child node; for leaf: primitive count (>0) */
    int is_leaf;
} kn_bvh_node_t;

struct kn_map_bvh {
    kn_bvh_node_t *nodes;
    int node_count;
    int node_cap;
    kn_bvh_prim_t *prims;
    int *order;
    int count;
};

/*
 * The rotation matrix R = Rx(rx) * Ry(ry) * Rz(rz), matching Three.js
 * Euler('XYZ'). This is a bit-for-bit port of
 * kr-server/src/sim.rs WorldCollider::rotation_matrix.
 */
static void box_rotation_matrix(const kn_map_box_t *b, double rm[3][3]) {
    double sx = sin(b->rot[0]), cx = cos(b->rot[0]);
    double sy = sin(b->rot[1]), cy = cos(b->rot[1]);
    double sz = sin(b->rot[2]), cz = cos(b->rot[2]);
    rm[0][0] = cy * cz;      rm[0][1] = -cy * sz;     rm[0][2] = sy;
    rm[1][0] = cx * sz + sx * sy * cz;
    rm[1][1] = cx * cz - sx * sy * sz;
    rm[1][2] = -sx * cy;
    rm[2][0] = sx * sz - cx * sy * cz;
    rm[2][1] = sx * cz + cx * sy * sz;
    rm[2][2] = cx * cy;
}

/* 1 when the box carries a non-zero rotation. */
static int box_has_rotation(const kn_map_box_t *b) {
    return fabs(b->rot[0]) > 1e-6 || fabs(b->rot[1]) > 1e-6 || fabs(b->rot[2]) > 1e-6;
}

static void init_bvh_prim(const kn_map_box_t *b, kn_bvh_prim_t *pr) {
    pr->half[0] = 0.5 * (b->max_x - b->min_x);
    pr->half[1] = 0.5 * (b->max_y - b->min_y);
    pr->half[2] = 0.5 * (b->max_z - b->min_z);
    pr->center[0] = 0.5 * (b->min_x + b->max_x);
    pr->center[1] = 0.5 * (b->min_y + b->max_y);
    pr->center[2] = 0.5 * (b->min_z + b->max_z);
    pr->has_rot = box_has_rotation(b);

    if (!pr->has_rot) {
        pr->lo[0] = b->min_x; pr->hi[0] = b->max_x;
        pr->lo[1] = b->min_y; pr->hi[1] = b->max_y;
        pr->lo[2] = b->min_z; pr->hi[2] = b->max_z;
        memset(pr->rm, 0, sizeof(pr->rm));
        return;
    }

    box_rotation_matrix(b, pr->rm);
    double ext[3];
    for (int i = 0; i < 3; i++) {
        ext[i] = fabs(pr->rm[i][0]) * pr->half[0] +
                 fabs(pr->rm[i][1]) * pr->half[1] +
                 fabs(pr->rm[i][2]) * pr->half[2] + 1e-6;
        pr->lo[i] = pr->center[i] - ext[i];
        pr->hi[i] = pr->center[i] + ext[i];
    }
}

static int bvh_build_node(kn_map_bvh_t *bvh, int start, int count) {
    if (bvh->node_count >= bvh->node_cap) {
        return -1;
    }
    int idx = bvh->node_count++;
    kn_bvh_node_t *node = &bvh->nodes[idx];

    double bmin[3] = {1e30, 1e30, 1e30};
    double bmax[3] = {-1e30, -1e30, -1e30};
    double cmin[3] = {1e30, 1e30, 1e30};
    double cmax[3] = {-1e30, -1e30, -1e30};
    for (int i = start; i < start + count; i++) {
        const kn_bvh_prim_t *pr = &bvh->prims[bvh->order[i]];
        for (int a = 0; a < 3; a++) {
            if (pr->lo[a] < bmin[a]) bmin[a] = pr->lo[a];
            if (pr->hi[a] > bmax[a]) bmax[a] = pr->hi[a];
            if (pr->center[a] < cmin[a]) cmin[a] = pr->center[a];
            if (pr->center[a] > cmax[a]) cmax[a] = pr->center[a];
        }
    }
    /* Small pad ensures conservative pruning with floating point rays. */
    for (int a = 0; a < 3; a++) {
        node->lo[a] = bmin[a] - 1e-6;
        node->hi[a] = bmax[a] + 1e-6;
    }

    if (count <= 4) {
        node->is_leaf = 1;
        node->left = start;
        node->right = count;
        return idx;
    }

    double ext0 = cmax[0] - cmin[0];
    double ext1 = cmax[1] - cmin[1];
    double ext2 = cmax[2] - cmin[2];
    int axis = 0;
    double best_ext = ext0;
    if (ext1 > best_ext) { axis = 1; best_ext = ext1; }
    if (ext2 > best_ext) { axis = 2; best_ext = ext2; }

    if (best_ext < 1e-5) {
        node->is_leaf = 1;
        node->left = start;
        node->right = count;
        return idx;
    }

    double split = 0.5 * (cmin[axis] + cmax[axis]);
    int mid = start;
    for (int i = start; i < start + count; i++) {
        if (bvh->prims[bvh->order[i]].center[axis] < split) {
            int tmp = bvh->order[i];
            bvh->order[i] = bvh->order[mid];
            bvh->order[mid] = tmp;
            mid++;
        }
    }

    int left_count = mid - start;
    if (left_count == 0 || left_count == count) {
        left_count = count / 2;
    }

    /* Re-read node pointer after recursive allocations/writes via index. */
    int lc = bvh_build_node(bvh, start, left_count);
    int rc = bvh_build_node(bvh, start + left_count, count - left_count);
    if (lc < 0 || rc < 0) return -1;
    bvh->nodes[idx].is_leaf = 0;
    bvh->nodes[idx].left = lc;
    bvh->nodes[idx].right = rc;
    return idx;
}

static kn_map_bvh_t *bvh_build(const kn_map_box_t *boxes, int count) {
    if (!boxes || count <= 0) return NULL;
    kn_map_bvh_t *bvh = (kn_map_bvh_t *)calloc(1, sizeof(kn_map_bvh_t));
    if (!bvh) return NULL;
    bvh->count = count;
    bvh->node_cap = count * 2;
    bvh->nodes = (kn_bvh_node_t *)malloc(sizeof(kn_bvh_node_t) * (size_t)bvh->node_cap);
    bvh->prims = (kn_bvh_prim_t *)malloc(sizeof(kn_bvh_prim_t) * (size_t)count);
    bvh->order = (int *)malloc(sizeof(int) * (size_t)count);
    if (!bvh->nodes || !bvh->prims || !bvh->order) {
        free(bvh->nodes);
        free(bvh->prims);
        free(bvh->order);
        free(bvh);
        return NULL;
    }
    for (int i = 0; i < count; i++) {
        init_bvh_prim(&boxes[i], &bvh->prims[i]);
        bvh->order[i] = i;
    }
    if (bvh_build_node(bvh, 0, count) < 0) {
        free(bvh->nodes);
        free(bvh->prims);
        free(bvh->order);
        free(bvh);
        return NULL;
    }
    return bvh;
}

static void bvh_free(kn_map_bvh_t *bvh) {
    if (!bvh) return;
    free(bvh->nodes);
    free(bvh->prims);
    free(bvh->order);
    free(bvh);
}

static void nav_free(kn_map_nav_t *nav);

int kn_map_load(const char *path, kn_map_t *map) {
    if (!path || !map) return -1;
    memset(map, 0, sizeof(*map));
    char *json = read_file(path);
    if (!json) return -1;

    double *pool = NULL;
    int pool_n = load_size_pool(json, &pool);

    const char *objs = json_find_key(json, "objects");
    int count = 0;
    if (objs && *objs == '[') {
        const char *p = json_skip_ws(objs + 1);
        kn_map_box_t *boxes = NULL;
        int cap = 0;
        while (*p && *p != ']') {
            /* Find the next object. */
            while (*p && *p != '{' && *p != ']') p++;
            if (*p != '{') break;
            const char *obj_start = p;
            int depth = 0;
            while (*p) {
                if (*p == '"') {
                    p++;
                    while (*p && *p != '"') {
                        if (*p == '\\') p++;
                        p++;
                    }
                    if (*p == '"') p++;
                    continue;
                }
                if (*p == '{') depth++;
                else if (*p == '}') {
                    depth--;
                    if (depth == 0) {
                        p++;
                        break;
                    }
                }
                p++;
            }
            if (depth != 0) break;

            kn_map_box_t box;
            if (load_object_box(obj_start, pool, pool_n, &box)) {
                if (count >= cap) {
                    int new_cap = cap ? cap * 2 : 256;
                    kn_map_box_t *nb = (kn_map_box_t *)realloc(map->boxes, sizeof(kn_map_box_t) * (size_t)new_cap);
                    if (!nb) break;
                    map->boxes = nb;
                    cap = new_cap;
                }
                map->boxes[count++] = box;
            }
            while (*p && *p != ',' && *p != ']') p++;
            if (*p == ',') p++;
        }
        (void)boxes;
    }
    free(pool);
    free(json);

    map->count = count;
    if (count > 0) {
        map->bvh = bvh_build(map->boxes, count);
    }
    snprintf(map->name, sizeof(map->name), "%s", path);
    return count > 0 ? 0 : -1;
}

void kn_map_free(kn_map_t *map) {
    if (!map) return;
    nav_free(map->nav);
    bvh_free(map->bvh);
    free(map->boxes);
    memset(map, 0, sizeof(*map));
}

/* ------------------------------------------------------------------ */
/* Ray casting                                                        */
/* ------------------------------------------------------------------ */

/*
 * Fast slab test using precomputed inverse direction.
 * Bit-for-bit identical to kr-server/src/sim.rs ray_aabb_hitscan.
 */
static inline double ray_aabb_hitscan_inv(const double origin[3], const double inv_dir[3],
                                          const int is_par[3], const double lo[3],
                                          const double hi[3], double max_dist) {
    double tmin = 0.0;
    double tmax = max_dist;
    for (int axis = 0; axis < 3; axis++) {
        double o = origin[axis];
        if (is_par[axis]) {
            if (o < lo[axis] || o > hi[axis]) return -1.0;
        } else {
            double inv = inv_dir[axis];
            double t1 = (lo[axis] - o) * inv;
            double t2 = (hi[axis] - o) * inv;
            if (t1 > t2) {
                double tmp = t1;
                t1 = t2;
                t2 = tmp;
            }
            if (t1 > tmin) tmin = t1;
            if (t2 < tmax) tmax = t2;
            if (tmin > tmax) return -1.0;
        }
    }
    return tmin;
}

static inline double ray_aabb_hitscan(const double origin[3], const double dir[3],
                                      const double lo[3], const double hi[3], double max_dist) {
    double tmin = 0.0;
    double tmax = max_dist;
    for (int axis = 0; axis < 3; axis++) {
        double o = origin[axis];
        double d = dir[axis];
        if (fabs(d) < 1e-9) {
            if (o < lo[axis] || o > hi[axis]) return -1.0;
        } else {
            double inv = 1.0 / d;
            double t1 = (lo[axis] - o) * inv;
            double t2 = (hi[axis] - o) * inv;
            if (t1 > t2) {
                double tmp = t1;
                t1 = t2;
                t2 = tmp;
            }
            if (t1 > tmin) tmin = t1;
            if (t2 < tmax) tmax = t2;
            if (tmin > tmax) return -1.0;
        }
    }
    return tmin;
}

static inline double ray_prim_hitscan(const kn_bvh_prim_t *pr, const double origin[3],
                                      const double dir[3], const double inv_dir[3],
                                      const int is_par[3], double max_dist) {
    if (!pr->has_rot) {
        return ray_aabb_hitscan_inv(origin, inv_dir, is_par, pr->lo, pr->hi, max_dist);
    }
    /* Fast world-AABB reject before transforming into local frame. */
    if (ray_aabb_hitscan_inv(origin, inv_dir, is_par, pr->lo, pr->hi, max_dist) < 0.0) {
        return -1.0;
    }
    double rel[3] = {origin[0] - pr->center[0], origin[1] - pr->center[1],
                     origin[2] - pr->center[2]};
    double local_o[3], local_d[3];
    for (int i = 0; i < 3; i++) {
        local_o[i] = rel[0] * pr->rm[0][i] + rel[1] * pr->rm[1][i] + rel[2] * pr->rm[2][i];
        local_d[i] = dir[0] * pr->rm[0][i] + dir[1] * pr->rm[1][i] + dir[2] * pr->rm[2][i];
    }
    double lo[3] = {-pr->half[0], -pr->half[1], -pr->half[2]};
    return ray_aabb_hitscan(local_o, local_d, lo, pr->half, max_dist);
}

static inline void precompute_ray(const double dir[3], double inv_dir[3], int is_par[3]) {
    for (int a = 0; a < 3; a++) {
        if (fabs(dir[a]) < 1e-9) {
            is_par[a] = 1;
            inv_dir[a] = 0.0;
        } else {
            is_par[a] = 0;
            inv_dir[a] = 1.0 / dir[a];
        }
    }
}

/*
 * Is the segment from A to B blocked by map geometry?
 *
 * Mirrors kr-server/src/simbots.rs has_line_of_sight:
 *   - the segment is shortened by 0.15 units at the target end,
 *   - a box blocks when the ray hits it within that shortened length,
 *   - the ray test honours the box rotation.
 */
int kn_map_segment_blocked(const kn_map_t *map, const double a[3], const double b[3]) {
    if (!map || !map->count) return 0;
    double d[3] = {b[0] - a[0], b[1] - a[1], b[2] - a[2]};
    double dist = sqrt(d[0] * d[0] + d[1] * d[1] + d[2] * d[2]);
    if (dist <= 1e-4) return 0;
    double dir[3] = {d[0] / dist, d[1] / dist, d[2] / dist};
    double max_d = dist - 0.15;
    if (max_d <= 0.0) return 0;

    double inv_dir[3];
    int is_par[3];
    precompute_ray(dir, inv_dir, is_par);

    const kn_map_bvh_t *bvh = map->bvh;
    if (!bvh || bvh->node_count == 0) {
        for (int i = 0; i < map->count; i++) {
            kn_bvh_prim_t pr;
            init_bvh_prim(&map->boxes[i], &pr);
            if (ray_prim_hitscan(&pr, a, dir, inv_dir, is_par, max_d) >= 0.0) return 1;
        }
        return 0;
    }

    int stack[64];
    int sp = 0;
    stack[sp++] = 0;
    while (sp > 0) {
        const kn_bvh_node_t *node = &bvh->nodes[stack[--sp]];
        if (ray_aabb_hitscan_inv(a, inv_dir, is_par, node->lo, node->hi, max_d) < 0.0) {
            continue;
        }
        if (node->is_leaf) {
            int end = node->left + node->right;
            for (int i = node->left; i < end; i++) {
                if (ray_prim_hitscan(&bvh->prims[bvh->order[i]], a, dir, inv_dir, is_par, max_d) >=
                    0.0) {
                    return 1;
                }
            }
        } else {
            stack[sp++] = node->right;
            stack[sp++] = node->left;
        }
    }
    return 0;
}

/*
 * How far along the direction can we see, capped at max_dist?
 *
 * Mirrors kr-server/src/simbots.rs probe_horizontal_rays: a hit closer than
 * 0.05 units is ignored (the origin can be inside a collider), and the box
 * rotation is honoured.
 */
double kn_map_ray_distance(const kn_map_t *map, const double origin[3], const double dir[3],
                           double max_dist) {
    if (!map || !map->count) return max_dist;
    double best = max_dist;
    double inv_dir[3];
    int is_par[3];
    precompute_ray(dir, inv_dir, is_par);

    const kn_map_bvh_t *bvh = map->bvh;
    if (!bvh || bvh->node_count == 0) {
        for (int i = 0; i < map->count; i++) {
            kn_bvh_prim_t pr;
            init_bvh_prim(&map->boxes[i], &pr);
            double t = ray_prim_hitscan(&pr, origin, dir, inv_dir, is_par, best);
            if (t >= 0.05 && t < best) best = t;
        }
        return best;
    }

    int stack[64];
    int sp = 0;
    stack[sp++] = 0;
    while (sp > 0) {
        const kn_bvh_node_t *node = &bvh->nodes[stack[--sp]];
        if (node->is_leaf) {
            int end = node->left + node->right;
            for (int i = node->left; i < end; i++) {
                double t =
                    ray_prim_hitscan(&bvh->prims[bvh->order[i]], origin, dir, inv_dir, is_par, best);
                if (t >= 0.05 && t < best) best = t;
            }
        } else {
            const kn_bvh_node_t *ln = &bvh->nodes[node->left];
            const kn_bvh_node_t *rn = &bvh->nodes[node->right];
            double tl = ray_aabb_hitscan_inv(origin, inv_dir, is_par, ln->lo, ln->hi, best);
            double tr = ray_aabb_hitscan_inv(origin, inv_dir, is_par, rn->lo, rn->hi, best);
            if (tl >= 0.0 && tr >= 0.0) {
                /* Visit closer child first to tighten best sooner. */
                if (tl < tr) {
                    stack[sp++] = node->right;
                    stack[sp++] = node->left;
                } else {
                    stack[sp++] = node->left;
                    stack[sp++] = node->right;
                }
            } else if (tl >= 0.0) {
                stack[sp++] = node->left;
            } else if (tr >= 0.0) {
                stack[sp++] = node->right;
            }
        }
    }
    return best;
}

/* ------------------------------------------------------------------ */
/* 3D-layered Grid A* Navigation over kn_map_t boxes                  */
/* Inspired by KrunkNative shared/src/bot_nav.c (pure C11, immutable  */
/* after build; per-bot stuck penalties passed into find_path).       */
/* ------------------------------------------------------------------ */

#define KN_NAV_CELL 10.0
#define KN_NAV_RADIUS 2.6
#define KN_NAV_HEIGHT 11.0
#define KN_NAV_STEP 3.5
#define KN_NAV_JUMP 9.5
#define KN_NAV_DROP 64.0
#define KN_NAV_LAYERS 4
#define KN_NAV_MAX_CELLS 32768
#define KN_NAV_MAX_NODES 65536
#define KN_NAV_BUCKET 32.0
#define KN_NAV_JUMP_COST 10.0
#define KN_NAV_DROP_COST 6.0
#define KN_NAV_STUCK_PENALTY 140.0
#define KN_NAV_STUCK_RADIUS 18.0

typedef struct {
    double x, y, z;
    int32_t link[8];
    uint8_t kind[8]; /* 0 = walk, 1 = jump, 2 = drop */
    uint8_t degree;
} kn_nav_node_t;

typedef struct {
    double x0, x1, y0, y1, z0, z1;
} kn_nav_box_t;

struct kn_map_nav {
    double x0, z0;
    int w, h;
    int32_t *cell_first; /* w * h + 1 offsets into nodes */
    kn_nav_node_t *nodes;
    int node_count;
    kn_nav_box_t *boxes;
    int box_count;
    int32_t *bucket_first;
    int32_t *bucket_items;
    int bw, bh;
    double bx0, bz0;
};

/* Thread-local reusable A* scratch with generation stamps + heap_pos for
 * O(1) reset and O(log V) decrease-key without per-call malloc/free. */
typedef struct {
    float *g_score;
    int32_t *parent;
    uint32_t *open_gen;
    uint32_t *closed_gen;
    int32_t *heap;
    int32_t *heap_pos;
    float *heap_f;
    int cap;
    uint32_t gen;
} kn_astar_scratch_t;

static _Thread_local kn_astar_scratch_t g_astar_scratch = {0};

static int astar_scratch_prepare(kn_astar_scratch_t *s, int n) {
    if (n <= 0) return 0;
    if (n > s->cap) {
        int new_cap = s->cap > 0 ? s->cap : 1024;
        while (new_cap < n) new_cap *= 2;
        free(s->g_score);
        free(s->parent);
        free(s->open_gen);
        free(s->closed_gen);
        free(s->heap);
        free(s->heap_pos);
        free(s->heap_f);
        s->g_score = (float *)malloc(sizeof(float) * (size_t)new_cap);
        s->parent = (int32_t *)malloc(sizeof(int32_t) * (size_t)new_cap);
        s->open_gen = (uint32_t *)calloc((size_t)new_cap, sizeof(uint32_t));
        s->closed_gen = (uint32_t *)calloc((size_t)new_cap, sizeof(uint32_t));
        s->heap = (int32_t *)malloc(sizeof(int32_t) * (size_t)new_cap);
        s->heap_pos = (int32_t *)malloc(sizeof(int32_t) * (size_t)new_cap);
        s->heap_f = (float *)malloc(sizeof(float) * (size_t)new_cap);
        if (!s->g_score || !s->parent || !s->open_gen || !s->closed_gen ||
            !s->heap || !s->heap_pos || !s->heap_f) {
            free(s->g_score);
            free(s->parent);
            free(s->open_gen);
            free(s->closed_gen);
            free(s->heap);
            free(s->heap_pos);
            free(s->heap_f);
            memset(s, 0, sizeof(*s));
            return 0;
        }
        s->cap = new_cap;
        s->gen = 0;
    }
    if (++s->gen == 0) {
        memset(s->open_gen, 0, sizeof(uint32_t) * (size_t)s->cap);
        memset(s->closed_gen, 0, sizeof(uint32_t) * (size_t)s->cap);
        s->gen = 1;
    }
    return 1;
}

static inline void astar_heap_swap(kn_astar_scratch_t *s, int i, int j) {
    int32_t ni = s->heap[i];
    int32_t nj = s->heap[j];
    float fi = s->heap_f[i];
    float fj = s->heap_f[j];
    s->heap[i] = nj;
    s->heap[j] = ni;
    s->heap_f[i] = fj;
    s->heap_f[j] = fi;
    s->heap_pos[nj] = i;
    s->heap_pos[ni] = j;
}

static inline void astar_heap_sift_up(kn_astar_scratch_t *s, int i) {
    while (i > 0) {
        int pi = (i - 1) / 2;
        if (s->heap_f[pi] <= s->heap_f[i]) break;
        astar_heap_swap(s, pi, i);
        i = pi;
    }
}

static inline void astar_heap_sift_down(kn_astar_scratch_t *s, int heap_sz, int i) {
    for (;;) {
        int l = i * 2 + 1;
        int r = l + 1;
        int sm = i;
        if (l < heap_sz && s->heap_f[l] < s->heap_f[sm]) sm = l;
        if (r < heap_sz && s->heap_f[r] < s->heap_f[sm]) sm = r;
        if (sm == i) break;
        astar_heap_swap(s, i, sm);
        i = sm;
    }
}

static inline double nav_dist_xz(double ax, double az, double bx, double bz) {
    double dx = ax - bx;
    double dz = az - bz;
    return sqrt(dx * dx + dz * dz);
}

static inline double nav_heur_3d(double ax, double ay, double az,
                                 double gx, double gy, double gz) {
    double dx = ax - gx;
    double dy = ay - gy;
    double dz = az - gz;
    return sqrt(dx * dx + dy * dy + dz * dz);
}

/* 3-ray radius sweep (center + left/right KN_NAV_RADIUS) at waist (y+5.5)
 * and head (y+9.5) heights. Returns 1 when all rays are clear, 0 if blocked. */
static int nav_sweep_clear(const kn_map_t *map,
                           double ax, double ay, double az,
                           double bx, double by, double bz) {
    double base_y = (ay > by) ? ay : by;
    double waist_y = base_y + 5.5;
    double head_y = base_y + 9.5;
    double dx = bx - ax;
    double dz = bz - az;
    double len = sqrt(dx * dx + dz * dz);

    double ca[3] = {ax, waist_y, az};
    double cb[3] = {bx, waist_y, bz};
    if (kn_map_segment_blocked(map, ca, cb)) return 0;

    if (len > 1e-4) {
        double ox = (-dz / len) * KN_NAV_RADIUS;
        double oz = (dx / len) * KN_NAV_RADIUS;
        double la[3] = {ax + ox, waist_y, az + oz};
        double lb[3] = {bx + ox, waist_y, bz + oz};
        if (kn_map_segment_blocked(map, la, lb)) return 0;
        double ra[3] = {ax - ox, waist_y, az - oz};
        double rb[3] = {bx - ox, waist_y, bz - oz};
        if (kn_map_segment_blocked(map, ra, rb)) return 0;

        double ha[3] = {ax, head_y, az};
        double hb[3] = {bx, head_y, bz};
        if (kn_map_segment_blocked(map, ha, hb)) return 0;
        double hla[3] = {ax + ox, head_y, az + oz};
        double hlb[3] = {bx + ox, head_y, bz + oz};
        if (kn_map_segment_blocked(map, hla, hlb)) return 0;
        double hra[3] = {ax - ox, head_y, az - oz};
        double hrb[3] = {bx - ox, head_y, bz - oz};
        if (kn_map_segment_blocked(map, hra, hrb)) return 0;
    } else {
        double ha[3] = {ax, head_y, az};
        double hb[3] = {bx, head_y, bz};
        if (kn_map_segment_blocked(map, ha, hb)) return 0;
    }
    return 1;
}

static const int k_nav_dx[8] = {1, -1, 0, 0, 1, 1, -1, -1};
static const int k_nav_dz[8] = {0, 0, 1, -1, 1, -1, 1, -1};

static void nav_free(kn_map_nav_t *nav) {
    if (!nav) return;
    free(nav->cell_first);
    free(nav->nodes);
    free(nav->boxes);
    free(nav->bucket_first);
    free(nav->bucket_items);
    free(nav);
}

static int nav_bucket_idx(const kn_map_nav_t *nav, double x, double z) {
    int bx = (int)floor((x - nav->bx0) / KN_NAV_BUCKET);
    int bz = (int)floor((z - nav->bz0) / KN_NAV_BUCKET);
    if (bx < 0) bx = 0;
    if (bz < 0) bz = 0;
    if (bx >= nav->bw) bx = nav->bw - 1;
    if (bz >= nav->bh) bz = nav->bh - 1;
    return bz * nav->bw + bx;
}

static int nav_body_clear(const kn_map_nav_t *nav, double x, double y, double z) {
    const double r = KN_NAV_RADIUS;
    const double y_lo = y + KN_NAV_STEP;
    const double y_hi = y + KN_NAV_HEIGHT;
    int bx0 = (int)floor((x - r - nav->bx0) / KN_NAV_BUCKET);
    int bx1 = (int)floor((x + r - nav->bx0) / KN_NAV_BUCKET);
    int bz0 = (int)floor((z - r - nav->bz0) / KN_NAV_BUCKET);
    int bz1 = (int)floor((z + r - nav->bz0) / KN_NAV_BUCKET);
    if (bx0 < 0) bx0 = 0;
    if (bz0 < 0) bz0 = 0;
    if (bx1 >= nav->bw) bx1 = nav->bw - 1;
    if (bz1 >= nav->bh) bz1 = nav->bh - 1;
    for (int bz = bz0; bz <= bz1; bz++) {
        for (int bx = bx0; bx <= bx1; bx++) {
            int k = bz * nav->bw + bx;
            for (int i = nav->bucket_first[k]; i < nav->bucket_first[k + 1]; i++) {
                const kn_nav_box_t *b = &nav->boxes[nav->bucket_items[i]];
                if (b->x1 <= x - r || b->x0 >= x + r) continue;
                if (b->z1 <= z - r || b->z0 >= z + r) continue;
                if (b->y1 <= y_lo + 1e-4 || b->y0 >= y_hi - 1e-4) continue;
                return 0;
            }
        }
    }
    return 1;
}

static int nav_closest_node(const kn_map_nav_t *nav, double x, double y, double z,
                            double max_horiz) {
    int best = -1;
    double best_score = 1e30;
    int cx = (int)floor((x - nav->x0) / KN_NAV_CELL);
    int cz = (int)floor((z - nav->z0) / KN_NAV_CELL);
    int rad = (int)ceil(max_horiz / KN_NAV_CELL);
    if (rad < 2) rad = 2;
    if (rad > 10) rad = 10;
    int gx0 = cx - rad, gx1 = cx + rad;
    int gz0 = cz - rad, gz1 = cz + rad;
    if (gx0 < 0) gx0 = 0;
    if (gz0 < 0) gz0 = 0;
    if (gx1 >= nav->w) gx1 = nav->w - 1;
    if (gz1 >= nav->h) gz1 = nav->h - 1;
    for (int gz = gz0; gz <= gz1; gz++) {
        for (int gx = gx0; gx <= gx1; gx++) {
            int cell = gz * nav->w + gx;
            for (int ni = nav->cell_first[cell]; ni < nav->cell_first[cell + 1]; ni++) {
                const kn_nav_node_t *nd = &nav->nodes[ni];
                double dx = nd->x - x;
                double dy = nd->y - y;
                double dz = nd->z - z;
                double hdist = sqrt(dx * dx + dz * dz);
                if (hdist > max_horiz) continue;
                double score = hdist + fabs(dy) * 1.8;
                if (score < best_score) {
                    best_score = score;
                    best = ni;
                }
            }
        }
    }
    return best;
}

int kn_map_nav_build(kn_map_t *map) {
    if (!map || map->count <= 0) return -1;

    /* Compute conservative world AABBs for all solid boxes. */
    kn_nav_box_t *boxes = (kn_nav_box_t *)malloc(sizeof(kn_nav_box_t) * (size_t)map->count);
    if (!boxes) return -1;
    double min_x = 1e30, max_x = -1e30, min_z = 1e30, max_z = -1e30;
    for (int i = 0; i < map->count; i++) {
        kn_bvh_prim_t pr;
        init_bvh_prim(&map->boxes[i], &pr);
        boxes[i].x0 = pr.lo[0];
        boxes[i].x1 = pr.hi[0];
        boxes[i].y0 = pr.lo[1];
        boxes[i].y1 = pr.hi[1];
        boxes[i].z0 = pr.lo[2];
        boxes[i].z1 = pr.hi[2];
        /* Clamp crazy border walls out of the grid bounds. */
        double sx = boxes[i].x1 - boxes[i].x0;
        double sz = boxes[i].z1 - boxes[i].z0;
        if (sx < 1200.0 && sz < 1200.0) {
            if (boxes[i].x0 < min_x) min_x = boxes[i].x0;
            if (boxes[i].x1 > max_x) max_x = boxes[i].x1;
            if (boxes[i].z0 < min_z) min_z = boxes[i].z0;
            if (boxes[i].z1 > max_z) max_z = boxes[i].z1;
        }
    }
    if (min_x >= max_x || min_z >= max_z) {
        free(boxes);
        return -1;
    }

    /* Clamp extreme maps to a bounded playable window around the center. */
    double cx = 0.5 * (min_x + max_x);
    double cz = 0.5 * (min_z + max_z);
    if (max_x - min_x > 1100.0) { min_x = cx - 550.0; max_x = cx + 550.0; }
    if (max_z - min_z > 1100.0) { min_z = cz - 550.0; max_z = cz + 550.0; }

    int w = (int)ceil((max_x - min_x) / KN_NAV_CELL);
    int h = (int)ceil((max_z - min_z) / KN_NAV_CELL);
    if (w < 1) w = 1;
    if (h < 1) h = 1;
    if ((long)w * (long)h > KN_NAV_MAX_CELLS) {
        /* Cap huge maps evenly around center. */
        double max_span = sqrt((double)KN_NAV_MAX_CELLS) * KN_NAV_CELL;
        min_x = cx - 0.5 * max_span;
        max_x = cx + 0.5 * max_span;
        min_z = cz - 0.5 * max_span;
        max_z = cz + 0.5 * max_span;
        w = (int)floor(max_span / KN_NAV_CELL);
        h = w;
    }

    kn_map_nav_t *nav = (kn_map_nav_t *)calloc(1, sizeof(kn_map_nav_t));
    if (!nav) {
        free(boxes);
        return -1;
    }
    nav->x0 = min_x;
    nav->z0 = min_z;
    nav->w = w;
    nav->h = h;
    nav->boxes = boxes;
    nav->box_count = map->count;

    /* Build spatial hash over boxes. */
    nav->bx0 = min_x - KN_NAV_CELL;
    nav->bz0 = min_z - KN_NAV_CELL;
    nav->bw = (int)ceil((max_x - min_x + 2.0 * KN_NAV_CELL) / KN_NAV_BUCKET) + 1;
    nav->bh = (int)ceil((max_z - min_z + 2.0 * KN_NAV_CELL) / KN_NAV_BUCKET) + 1;
    int nbuck = nav->bw * nav->bh;
    int *bcount = (int *)calloc((size_t)nbuck, sizeof(int));
    nav->bucket_first = (int32_t *)calloc((size_t)(nbuck + 1), sizeof(int32_t));
    if (!bcount || !nav->bucket_first) {
        free(bcount);
        nav_free(nav);
        return -1;
    }
    for (int i = 0; i < map->count; i++) {
        const kn_nav_box_t *b = &boxes[i];
        int bx0 = (int)floor((b->x0 - nav->bx0) / KN_NAV_BUCKET);
        int bx1 = (int)floor((b->x1 - nav->bx0) / KN_NAV_BUCKET);
        int bz0 = (int)floor((b->z0 - nav->bz0) / KN_NAV_BUCKET);
        int bz1 = (int)floor((b->z1 - nav->bz0) / KN_NAV_BUCKET);
        if (bx1 < 0 || bz1 < 0 || bx0 >= nav->bw || bz0 >= nav->bh) continue;
        if (bx0 < 0) bx0 = 0;
        if (bz0 < 0) bz0 = 0;
        if (bx1 >= nav->bw) bx1 = nav->bw - 1;
        if (bz1 >= nav->bh) bz1 = nav->bh - 1;
        for (int bz = bz0; bz <= bz1; bz++) {
            for (int bx = bx0; bx <= bx1; bx++) {
                bcount[bz * nav->bw + bx]++;
            }
        }
    }
    int total_items = 0;
    for (int k = 0; k < nbuck; k++) {
        nav->bucket_first[k] = total_items;
        total_items += bcount[k];
        bcount[k] = nav->bucket_first[k];
    }
    nav->bucket_first[nbuck] = total_items;
    nav->bucket_items = (int32_t *)malloc(sizeof(int32_t) * (size_t)(total_items > 0 ? total_items : 1));
    if (!nav->bucket_items) {
        free(bcount);
        nav_free(nav);
        return -1;
    }
    for (int i = 0; i < map->count; i++) {
        const kn_nav_box_t *b = &boxes[i];
        int bx0 = (int)floor((b->x0 - nav->bx0) / KN_NAV_BUCKET);
        int bx1 = (int)floor((b->x1 - nav->bx0) / KN_NAV_BUCKET);
        int bz0 = (int)floor((b->z0 - nav->bz0) / KN_NAV_BUCKET);
        int bz1 = (int)floor((b->z1 - nav->bz0) / KN_NAV_BUCKET);
        if (bx1 < 0 || bz1 < 0 || bx0 >= nav->bw || bz0 >= nav->bh) continue;
        if (bx0 < 0) bx0 = 0;
        if (bz0 < 0) bz0 = 0;
        if (bx1 >= nav->bw) bx1 = nav->bw - 1;
        if (bz1 >= nav->bh) bz1 = nav->bh - 1;
        for (int bz = bz0; bz <= bz1; bz++) {
            for (int bx = bx0; bx <= bx1; bx++) {
                int k = bz * nav->bw + bx;
                nav->bucket_items[bcount[k]++] = i;
            }
        }
    }
    free(bcount);

    /* Sample walkable surface layers per grid cell. */
    int ncells = w * h;
    nav->cell_first = (int32_t *)calloc((size_t)(ncells + 1), sizeof(int32_t));
    int node_cap = ncells < 1024 ? 2048 : ncells * 2;
    if (node_cap > KN_NAV_MAX_NODES) node_cap = KN_NAV_MAX_NODES;
    nav->nodes = (kn_nav_node_t *)malloc(sizeof(kn_nav_node_t) * (size_t)node_cap);
    if (!nav->cell_first || !nav->nodes) {
        nav_free(nav);
        return -1;
    }

    int node_count = 0;
    for (int gz = 0; gz < h; gz++) {
        double sz = min_z + ((double)gz + 0.5) * KN_NAV_CELL;
        for (int gx = 0; gx < w; gx++) {
            double sx = min_x + ((double)gx + 0.5) * KN_NAV_CELL;
            int cell = gz * w + gx;
            nav->cell_first[cell] = node_count;
            if (node_count >= KN_NAV_MAX_NODES) continue;

            double tops[KN_NAV_LAYERS];
            int ntops = 0;
            int bk = nav_bucket_idx(nav, sx, sz);
            for (int i = nav->bucket_first[bk]; i < nav->bucket_first[bk + 1]; i++) {
                const kn_nav_box_t *b = &nav->boxes[nav->bucket_items[i]];
                if (sx < b->x0 || sx > b->x1 || sz < b->z0 || sz > b->z1) continue;
                /* Skip very tall boundary slabs. */
                if (b->y1 > 220.0) continue;
                double y = b->y1;
                if (!nav_body_clear(nav, sx, y, sz)) continue;
                int dup = 0;
                for (int t = 0; t < ntops; t++) {
                    if (fabs(tops[t] - y) < 3.0) { dup = 1; break; }
                }
                if (dup) continue;
                if (ntops < KN_NAV_LAYERS) tops[ntops++] = y;
            }

            /* Try small sub-offsets if cell center is blocked (narrow doorways). */
            if (ntops == 0) {
                static const double offs[4][2] = {{2.5, 0.0}, {-2.5, 0.0}, {0.0, 2.5}, {0.0, -2.5}};
                for (int oi = 0; oi < 4 && ntops == 0; oi++) {
                    double ox = sx + offs[oi][0];
                    double oz = sz + offs[oi][1];
                    int obk = nav_bucket_idx(nav, ox, oz);
                    for (int i = nav->bucket_first[obk]; i < nav->bucket_first[obk + 1]; i++) {
                        const kn_nav_box_t *b = &nav->boxes[nav->bucket_items[i]];
                        if (ox < b->x0 || ox > b->x1 || oz < b->z0 || oz > b->z1) continue;
                        if (b->y1 > 220.0) continue;
                        double y = b->y1;
                        if (!nav_body_clear(nav, ox, y, oz)) continue;
                        sx = ox;
                        sz = oz;
                        tops[ntops++] = y;
                        break;
                    }
                }
            }

            for (int t = 0; t < ntops && node_count < KN_NAV_MAX_NODES; t++) {
                if (node_count >= node_cap) {
                    int ncap = node_cap * 2;
                    if (ncap > KN_NAV_MAX_NODES) ncap = KN_NAV_MAX_NODES;
                    kn_nav_node_t *nn = (kn_nav_node_t *)realloc(
                        nav->nodes, sizeof(kn_nav_node_t) * (size_t)ncap);
                    if (!nn) break;
                    nav->nodes = nn;
                    node_cap = ncap;
                }
                kn_nav_node_t *nd = &nav->nodes[node_count++];
                nd->x = sx;
                nd->y = tops[t];
                nd->z = sz;
                nd->degree = 0;
                for (int d = 0; d < 8; d++) {
                    nd->link[d] = -1;
                    nd->kind[d] = 0;
                }
            }
        }
    }
    nav->cell_first[ncells] = node_count;
    nav->node_count = node_count;

    /* Connect 8-neighbor links (walk, jump up, drop down). */
    for (int gz = 0; gz < h; gz++) {
        for (int gx = 0; gx < w; gx++) {
            int cell = gz * w + gx;
            for (int ni = nav->cell_first[cell]; ni < nav->cell_first[cell + 1]; ni++) {
                kn_nav_node_t *a = &nav->nodes[ni];
                for (int d = 0; d < 8; d++) {
                    int nx = gx + k_nav_dx[d];
                    int nz = gz + k_nav_dz[d];
                    if (nx < 0 || nz < 0 || nx >= w || nz >= h) continue;
                    int ncell = nz * w + nx;
                    int best_b = -1;
                    double best_dy = 1e9;
                    uint8_t best_kind = 0;
                    for (int nj = nav->cell_first[ncell]; nj < nav->cell_first[ncell + 1]; nj++) {
                        const kn_nav_node_t *b = &nav->nodes[nj];
                        double dy = b->y - a->y;
                        uint8_t kind = 0;
                        if (dy > KN_NAV_JUMP || dy < -KN_NAV_DROP) continue;
                        if (dy > KN_NAV_STEP) kind = 1;
                        else if (dy < -KN_NAV_STEP) kind = 2;
                        double ady = fabs(dy);
                        if (ady < best_dy) {
                            best_dy = ady;
                            best_b = nj;
                            best_kind = kind;
                        }
                    }
                    if (best_b < 0) continue;
                    /* Check 3-ray body-radius clearance at waist (y+5.5) and head (y+9.5). */
                    const kn_nav_node_t *b = &nav->nodes[best_b];
                    if (!nav_sweep_clear(map, a->x, a->y, a->z, b->x, b->y, b->z)) continue;
                    a->link[d] = best_b;
                    a->kind[d] = best_kind;
                    a->degree++;
                }
            }
        }
    }

    /* Drop build-only spatial hash and box arrays to save per-map memory. */
    free(nav->boxes);
    nav->boxes = NULL;
    nav->box_count = 0;
    free(nav->bucket_first);
    nav->bucket_first = NULL;
    free(nav->bucket_items);
    nav->bucket_items = NULL;
    nav->bw = 0;
    nav->bh = 0;

    if (map->nav) {
        nav_free(map->nav);
    }
    map->nav = nav;
    return node_count;
}

int kn_map_nav_node_count(const kn_map_t *map) {
    return (map && map->nav) ? map->nav->node_count : 0;
}

int kn_map_nav_find_path(const kn_map_t *map, const double start[3], const double goal[3],
                         const double pen_pts[][3], int pen_count,
                         double out_pts[][3], int max_out) {
    if (!map || !map->nav || !start || !goal || !out_pts || max_out <= 0) return 0;
    const kn_map_nav_t *nav = map->nav;
    if (nav->node_count <= 0) return 0;

    int s_idx = nav_closest_node(nav, start[0], start[1], start[2], 60.0);
    int g_idx = nav_closest_node(nav, goal[0], goal[1], goal[2], 80.0);
    if (s_idx < 0 || g_idx < 0) return 0;
    if (s_idx == g_idx) {
        out_pts[0][0] = nav->nodes[g_idx].x;
        out_pts[0][1] = nav->nodes[g_idx].y;
        out_pts[0][2] = nav->nodes[g_idx].z;
        return 1;
    }

    int n = nav->node_count;
    kn_astar_scratch_t *sc = &g_astar_scratch;
    if (!astar_scratch_prepare(sc, n)) return 0;
    const uint32_t gen = sc->gen;

    const double gx = nav->nodes[g_idx].x;
    const double gy = nav->nodes[g_idx].y;
    const double gz = nav->nodes[g_idx].z;
    int heap_sz = 0;
    double sh = nav_heur_3d(nav->nodes[s_idx].x, nav->nodes[s_idx].y, nav->nodes[s_idx].z,
                            gx, gy, gz);
    sc->open_gen[s_idx] = gen;
    sc->g_score[s_idx] = 0.0f;
    sc->parent[s_idx] = -1;
    sc->heap[heap_sz] = s_idx;
    sc->heap_f[heap_sz] = (float)sh;
    sc->heap_pos[s_idx] = heap_sz;
    heap_sz++;

    int best_reached = s_idx;
    double best_h = sh;
    int found = 0;
    int exp_limit = 6000;
    int expanded = 0;

    while (heap_sz > 0 && expanded < exp_limit) {
        int cur = sc->heap[0];
        sc->heap_pos[cur] = -1;
        heap_sz--;
        if (heap_sz > 0) {
            sc->heap[0] = sc->heap[heap_sz];
            sc->heap_f[0] = sc->heap_f[heap_sz];
            sc->heap_pos[sc->heap[0]] = 0;
            astar_heap_sift_down(sc, heap_sz, 0);
        }
        if (sc->closed_gen[cur] == gen) continue;
        sc->closed_gen[cur] = gen;
        expanded++;

        if (cur == g_idx) {
            best_reached = cur;
            found = 1;
            break;
        }
        const kn_nav_node_t *cn = &nav->nodes[cur];
        double ch = nav_heur_3d(cn->x, cn->y, cn->z, gx, gy, gz);
        if (ch < best_h) {
            best_h = ch;
            best_reached = cur;
        }

        for (int d = 0; d < 8; d++) {
            int nb = cn->link[d];
            if (nb < 0 || sc->closed_gen[nb] == gen) continue;
            const kn_nav_node_t *nn = &nav->nodes[nb];
            double step = (d < 4) ? KN_NAV_CELL : (KN_NAV_CELL * 1.41421356);
            if (cn->kind[d] == 1) step += KN_NAV_JUMP_COST;
            else if (cn->kind[d] == 2) step += KN_NAV_DROP_COST;
            if (pen_pts && pen_count > 0) {
                for (int p = 0; p < pen_count; p++) {
                    double pdx = nn->x - pen_pts[p][0];
                    double pdz = nn->z - pen_pts[p][2];
                    if (pdx * pdx + pdz * pdz < KN_NAV_STUCK_RADIUS * KN_NAV_STUCK_RADIUS) {
                        step += KN_NAV_STUCK_PENALTY;
                        break;
                    }
                }
            }
            float ng = sc->g_score[cur] + (float)step;
            int is_open = (sc->open_gen[nb] == gen);
            if (!is_open || ng < sc->g_score[nb]) {
                sc->g_score[nb] = ng;
                sc->parent[nb] = cur;
                float nf = ng + (float)nav_heur_3d(nn->x, nn->y, nn->z, gx, gy, gz);
                if (!is_open) {
                    sc->open_gen[nb] = gen;
                    sc->heap_pos[nb] = -1;
                }
                int pos = sc->heap_pos[nb];
                if (pos >= 0) {
                    sc->heap_f[pos] = nf;
                    astar_heap_sift_up(sc, pos);
                } else if (heap_sz < sc->cap) {
                    int i = heap_sz++;
                    sc->heap[i] = nb;
                    sc->heap_f[i] = nf;
                    sc->heap_pos[nb] = i;
                    astar_heap_sift_up(sc, i);
                }
            }
        }
    }

    /* Reconstruct path into temporary reverse buffer. */
    int rev[512];
    int rlen = 0;
    int cur = found ? g_idx : best_reached;
    while (cur >= 0 && cur != s_idx && rlen < 512) {
        rev[rlen++] = cur;
        cur = sc->parent[cur];
    }

    /* Write forward waypoints with 3-ray waist+head LOS smoothing. */
    int out_n = 0;
    int prev_i = rlen - 1;
    while (prev_i >= 0 && out_n < max_out) {
        int chosen = rev[prev_i];
        int next_i = prev_i - 1;
        /* Look ahead up to 3 hops if 3-ray body clearance is open and flat. */
        double py0 = nav->nodes[chosen].y;
        int best_skip = prev_i;
        for (int k = 1; k <= 3 && prev_i - k >= 0; k++) {
            int cand = rev[prev_i - k];
            if (fabs(nav->nodes[cand].y - py0) > 3.5) break;
            if (!nav_sweep_clear(map,
                                 nav->nodes[chosen].x, py0, nav->nodes[chosen].z,
                                 nav->nodes[cand].x, nav->nodes[cand].y, nav->nodes[cand].z)) {
                break;
            }
            best_skip = prev_i - k;
        }
        chosen = rev[best_skip];
        out_pts[out_n][0] = nav->nodes[chosen].x;
        out_pts[out_n][1] = nav->nodes[chosen].y;
        out_pts[out_n][2] = nav->nodes[chosen].z;
        out_n++;
        next_i = best_skip - 1;
        prev_i = next_i;
    }

    return out_n;
}

int kn_map_nav_pick_patrol(const kn_map_t *map, const double origin[3], uint32_t seed,
                           double out_pt[3]) {
    if (!map || !map->nav || !origin || !out_pt) return 0;
    const kn_map_nav_t *nav = map->nav;
    if (nav->node_count <= 0) return 0;

    uint32_t h = seed * 2654435761u + 0x9E3779B9u;
    int best = -1;
    double best_score = -1e9;
    int samples = nav->node_count < 64 ? nav->node_count : 64;
    for (int i = 0; i < samples; i++) {
        h ^= h << 13; h ^= h >> 17; h ^= h << 5;
        int idx = (int)(h % (uint32_t)nav->node_count);
        const kn_nav_node_t *nd = &nav->nodes[idx];
        if (nd->degree < 5) continue;
        double d = nav_dist_xz(nd->x, nd->z, origin[0], origin[2]);
        double score = (double)nd->degree * 10.0;
        if (d >= 70.0 && d <= 360.0) score += 80.0;
        else if (d >= 40.0) score += 30.0;
        else score -= 100.0;
        if (score > best_score) {
            best_score = score;
            best = idx;
        }
    }
    if (best < 0) return 0;
    out_pt[0] = nav->nodes[best].x;
    out_pt[1] = nav->nodes[best].y;
    out_pt[2] = nav->nodes[best].z;
    return 1;
}
