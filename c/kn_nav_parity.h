#ifndef KN_NAV_PARITY_H
#define KN_NAV_PARITY_H

/*
 * kn_nav_parity.h - KrunkNative bot traversal & locomotion parity helpers.
 *
 * Pure C11 header-only port of the highest-impact navigation, clearance,
 * ramp/ledge traversal, air-strafe, and path string-pulling logic from
 * KrunkNative/shared/src/{bot_nav.c,bot_path.c,bot_move.c}:
 *
 *   1. Multi-height body sweep & headroom checks (step-climb 3.05, jumpable
 *      waist-high crates up to 8.5 with clearance above, overhangs, ledges,
 *      and low ceilings).
 *   2. Body-width shoulder-checked segment clearance for clean doorway traversal.
 *   3. Multi-waypoint A* line-of-sight string-pulling + passed-waypoint advance.
 *   4. Krunker air-strafe velocity steering (LEFT/RIGHT key when yaw turns into
 *      the desired corner direction while airborne to preserve/build speed).
 *   5. Local lane avoidance with alternating preferred side and hop alignment.
 *
 * Uses only kn_map_los.h types and libm. No dynamic allocation.
 */

#include "kn_map_los.h"
#include <math.h>

#define KN_NAV_PI 3.14159265358979323846
#define KN_NAV_BODY_R 2.7       /* playerScale 2.45 + small margin */
#define KN_NAV_SHOULDER_OFF 2.3 /* body-width shoulder offset */
#define KN_NAV_FOOT_R 1.5       /* ground probe half-size (bridges tile seams) */
#define KN_NAV_HEIGHT 11.0      /* standing player height */
#define KN_NAV_CLIMB 3.05       /* climbHeight 3.0 (+ tolerance) */
#define KN_NAV_STEP 3.5         /* nav step tolerance */
#define KN_NAV_JUMP 8.5         /* highest ledge a standing jump reaches */
#define KN_NAV_HOP_HEADROOM 18.0/* free height above feet needed to bunny hop */
#define KN_NAV_SLOW_SPEED 12.0  /* horizontal units/s below which no run-up align needed */
#define KN_NAV_LOOKAHEAD_MAX 4  /* max waypoints to string-pull ahead */
#define KN_NAV_LOOKAHEAD_DIST 64.0
#define KN_NAV_CORNER_COS 0.866 /* cos 30 deg: aligned route continuation (bot_move.c BM_CORNER_COS) */

typedef enum {
    KN_SWEEP_CLEAR = 0,
    KN_SWEEP_LOW_OBSTACLE = 1, /* hoppable crate/curb (CLIMB < top - y <= JUMP) */
    KN_SWEEP_BLOCKED = 2,      /* wall, overhang, or low ceiling above obstacle */
    KN_SWEEP_EDGE = 3          /* drop deeper than max_drop */
} kn_nav_sweep_result_t;

static inline double kn_nav_wrap_pi(double d) {
    while (d > KN_NAV_PI) d -= 2.0 * KN_NAV_PI;
    while (d < -KN_NAV_PI) d += 2.0 * KN_NAV_PI;
    return d;
}

static inline double kn_nav_clamp(double x, double lo, double hi) {
    if (x < lo) return lo;
    if (x > hi) return hi;
    return x;
}

static inline int kn_nav_move_code(double look_yaw, double move_yaw) {
    double rel = kn_nav_wrap_pi(move_yaw - look_yaw);
    long k = lround(-rel / (KN_NAV_PI * 0.25));
    return (int)(((k % 8L) + 8L) % 8L);
}

/* Check if a box's cylinder circle (when is_cylinder != 0) overlaps [x0,x1]x[z0,z1]. */
static inline int kn_nav_box_overlaps_xz(const kn_map_box_t *b,
                                         double x0, double x1,
                                         double z0, double z1) {
    if (b->max_x <= x0 || b->min_x >= x1 || b->max_z <= z0 || b->min_z >= z1) {
        return 0;
    }
    if (b->is_cylinder) {
        double cx = 0.5 * (b->min_x + b->max_x);
        double cz = 0.5 * (b->min_z + b->max_z);
        double rx = 0.5 * (b->max_x - b->min_x);
        double rz = 0.5 * (b->max_z - b->min_z);
        double rad = (rx < rz) ? rx : rz;
        double qx = kn_nav_clamp(cx, x0, x1) - cx;
        double qz = kn_nav_clamp(cz, z0, z1) - cz;
        if (qx * qx + qz * qz >= rad * rad) return 0;
    }
    return 1;
}

/* Highest solid top between y - max_drop and y + up over square [x-half, x+half]. */
static inline int kn_nav_ground_at(const kn_map_t *map,
                                   double x, double y, double z,
                                   double max_drop, double up, double half,
                                   double *top_out) {
    if (!map || map->count <= 0) return 0;
    double best = -1e9;
    int found = 0;
    double x0 = x - half, x1 = x + half;
    double z0 = z - half, z1 = z + half;
    for (int i = 0; i < map->count; i++) {
        const kn_map_box_t *b = &map->boxes[i];
        if (b->max_y > y + up || b->max_y < y - max_drop) continue;
        if (!kn_nav_box_overlaps_xz(b, x0, x1, z0, z1)) continue;
        if (b->max_y > best) {
            best = b->max_y;
            found = 1;
        }
    }
    if (found && top_out) *top_out = best;
    return found;
}

/* Free height above feet at (x, y, z) over the player's body footprint. */
static inline double kn_nav_headroom(const kn_map_t *map,
                                     double x, double y, double z,
                                     double cap) {
    if (!map || map->count <= 0) return cap;
    double r = KN_NAV_BODY_R;
    double room = cap;
    for (int i = 0; i < map->count; i++) {
        const kn_map_box_t *b = &map->boxes[i];
        if (b->min_y <= y + KN_NAV_STEP) continue;
        if (b->min_y >= y + room) continue;
        if (!kn_nav_box_overlaps_xz(b, x - r, x + r, z - r, z + r)) continue;
        double h = b->min_y - y;
        if (h < room) room = h;
    }
    return room;
}

/*
 * Sweep a standing body from (x, y, z) along horizontal unit vector (dx, dz)
 * for `reach` units, following step-ups up to KN_NAV_CLIMB.
 * Returns:
 *   KN_SWEEP_CLEAR (0)        - clear walking path
 *   KN_SWEEP_LOW_OBSTACLE (1) - jumpable crate/ledge (*low_top set)
 *   KN_SWEEP_BLOCKED (2)      - wall, overhang, or low ceiling above obstacle
 *   KN_SWEEP_EDGE (3)         - no ground within max_drop
 */
static inline int kn_nav_body_sweep(const kn_map_t *map,
                                    double x, double y, double z,
                                    double dx, double dz,
                                    double reach, double max_drop,
                                    double *low_top, double *end_y) {
    if (!map || map->count <= 0) {
        if (end_y) *end_y = y;
        return KN_SWEEP_CLEAR;
    }
    const double r = KN_NAV_BODY_R;
    double cur_y = y;
    double prev_y = y;
    int result = KN_SWEEP_CLEAR;
    int steps = (int)(reach / 2.0) + 1;
    if (steps < 1) steps = 1;
    if (steps > 48) steps = 48;

    for (int i = 1; i <= steps; i++) {
        double t = (double)i * (reach / (double)steps);
        double px = x + dx * t;
        double pz = z + dz * t;

        double ground = cur_y;
        if (kn_nav_ground_at(map, px, cur_y, pz, max_drop, KN_NAV_CLIMB,
                             KN_NAV_FOOT_R, &ground)) {
            cur_y = ground;
        } else if (kn_nav_ground_at(map, px, cur_y, pz, 0.0, KN_NAV_JUMP,
                                    0.0, &ground)) {
            if (low_top) *low_top = ground;
            result = KN_SWEEP_LOW_OBSTACLE;
            cur_y = ground;
        } else {
            double wall_top = 0.0;
            if (kn_nav_ground_at(map, px, cur_y, pz, 0.0, KN_NAV_HEIGHT,
                                 0.0, &wall_top)) {
                return KN_SWEEP_BLOCKED;
            }
            if (end_y) *end_y = cur_y;
            return KN_SWEEP_EDGE;
        }

        double knee = cur_y + KN_NAV_CLIMB;
        double head = cur_y + KN_NAV_HEIGHT;
        int blocked = 0;
        int hard = 0;
        double block_top = -1e9;
        for (int bi = 0; bi < map->count; bi++) {
            const kn_map_box_t *b = &map->boxes[bi];
            if (b->min_y >= head || b->max_y <= knee) continue;
            if (b->max_y <= prev_y + KN_NAV_CLIMB) continue;
            if (!kn_nav_box_overlaps_xz(b, px - r, px + r, pz - r, pz + r)) continue;
            blocked = 1;
            if (b->max_y > cur_y + KN_NAV_JUMP || b->min_y > cur_y + KN_NAV_CLIMB) {
                hard = 1;
                break;
            }
            if (b->max_y > block_top) block_top = b->max_y;
        }
        if (hard) return KN_SWEEP_BLOCKED;
        if (blocked) {
            /* Verify standing clearance above the low obstacle top. */
            double top0 = block_top;
            double top1 = block_top + KN_NAV_HEIGHT;
            for (int bi = 0; bi < map->count; bi++) {
                const kn_map_box_t *b = &map->boxes[bi];
                if (b->min_y >= top1 || b->max_y <= top0 + 0.01) continue;
                if (!kn_nav_box_overlaps_xz(b, px - r, px + r, pz - r, pz + r)) continue;
                return KN_SWEEP_BLOCKED;
            }
            if (low_top) *low_top = block_top;
            result = KN_SWEEP_LOW_OBSTACLE;
            cur_y = block_top;
        }
        prev_y = cur_y;
    }
    if (end_y) *end_y = cur_y;
    return result;
}

/* Body-width segment check: center line + both shoulders at `lift` above feet. */
static inline int kn_nav_body_segment_clear(const kn_map_t *map,
                                            const double a[3],
                                            const double b[3],
                                            double lift) {
    if (!map) return 1;
    double dx = b[0] - a[0];
    double dz = b[2] - a[2];
    double len = hypot(dx, dz);
    double p0[3] = {a[0], a[1] + lift, a[2]};
    double p1[3] = {b[0], b[1] + lift, b[2]};
    if (kn_map_segment_blocked(map, p0, p1)) return 0;
    if (len < 1e-4) return 1;
    double ox = (-dz / len) * KN_NAV_SHOULDER_OFF;
    double oz = (dx / len) * KN_NAV_SHOULDER_OFF;
    double l0[3] = {a[0] + ox, a[1] + lift, a[2] + oz};
    double l1[3] = {b[0] + ox, b[1] + lift, b[2] + oz};
    double r0[3] = {a[0] - ox, a[1] + lift, a[2] - oz};
    double r1[3] = {b[0] - ox, b[1] + lift, b[2] - oz};
    if (kn_map_segment_blocked(map, l0, l1)) return 0;
    if (kn_map_segment_blocked(map, r0, r1)) return 0;
    return 1;
}

/* Returns 1 if horizontal velocity is aligned with (dx, dz) or speed is low. */
static inline int kn_nav_aligned(double vx, double vz, double dx, double dz) {
    double spd = hypot(vx, vz);
    if (spd < KN_NAV_SLOW_SPEED) return 1;
    return (vx * dx + vz * dz) >= 0.8 * spd;
}

/* Returns 1 if turning from segment (ax, az) to (bx, bz) stays within 30 deg
 * (dot >= KN_NAV_CORNER_COS), matching KrunkNative bot_move.c BM_CORNER_COS. */
static inline int kn_nav_corner_aligned(double ax, double az, double bx, double bz) {
    double la = sqrt(ax * ax + az * az);
    double lb = sqrt(bx * bx + bz * bz);
    if (la < 0.5 || lb < 0.5) return 1;
    return ((ax * bx + az * bz) / (la * lb)) >= KN_NAV_CORNER_COS;
}

/*
 * Check if waypoint `wp` has been passed along segment prev -> wp
 * (mirrors KrunkNative bot_path.c:bp_waypoint_done).
 */
static inline int kn_nav_waypoint_passed(double px, double py, double pz,
                                         const double prev[3],
                                         const double wp[3]) {
    if (fabs(py - wp[1]) > KN_NAV_STEP + 2.5) return 0;
    double d = hypot(wp[0] - px, wp[2] - pz);
    if (d < 5.5) return 1;
    double sx = wp[0] - prev[0];
    double sz = wp[2] - prev[2];
    double len = hypot(sx, sz);
    if (len < 1.0) return 0;
    double ux = sx / len;
    double uz = sz / len;
    double along = (px - wp[0]) * ux + (pz - wp[2]) * uz;
    double across = fabs(-(px - wp[0]) * uz + (pz - wp[2]) * ux);
    return (along > 0.0 && along < 12.0 && across < 4.0) ? 1 : 0;
}

/*
 * Multi-waypoint LOS string-pulling on the A* path.
 * Returns the farthest index in [cur_idx, min(path_len - 1, cur_idx + max_look)]
 * reachable via a body-width clear straight line with walkable ground.
 */
static inline int kn_nav_string_pull_idx(const kn_map_t *map,
                                         double px, double py, double pz,
                                         const double path[][3], int path_len,
                                         int cur_idx, int max_look) {
    if (!map || cur_idx >= path_len - 1) return cur_idx;
    int limit = cur_idx + max_look;
    if (limit >= path_len) limit = path_len - 1;
    double from[3] = {px, py, pz};
    int best = cur_idx;

    for (int j = cur_idx + 1; j <= limit; j++) {
        double d = hypot(path[j][0] - px, path[j][2] - pz);
        if (d > KN_NAV_LOOKAHEAD_DIST) break;
        if (fabs(path[j][1] - py) > KN_NAV_STEP + 1.0) break;
        if (d < 1.0) {
            best = j;
            continue;
        }
        if (!kn_nav_body_segment_clear(map, from, path[j], KN_NAV_STEP + 0.5)) break;
        if (!kn_nav_body_segment_clear(map, from, path[j], KN_NAV_HEIGHT - 2.0)) break;
        double dx = (path[j][0] - px) / d;
        double dz = (path[j][2] - pz) / d;
        double low_top = 0.0, end_y = py;
        int sw = kn_nav_body_sweep(map, px, py, pz, dx, dz, d, KN_NAV_STEP + 1.5,
                                   &low_top, &end_y);
        if (sw != KN_SWEEP_CLEAR) break;
        if (fabs(end_y - path[j][1]) > KN_NAV_STEP + 1.5) break;
        best = j;
    }
    return best;
}

/*
 * Krunker air-strafe velocity steering (ported from bot_move.c:296-310).
 * When airborne above speed threshold and turning toward desired direction:
 *   Returns 2 (RIGHT) or 6 (LEFT) to bend velocity smoothly without losing speed,
 *   or `cur_move_dir` if no strafe is appropriate.
 */
static inline int kn_nav_air_strafe_dir(double vx, double vz,
                                        double look_yaw, double prev_look_yaw,
                                        double want_move_yaw, int cur_move_dir) {
    double speed = hypot(vx, vz);
    if (speed < 18.0) return cur_move_dir;
    if (cur_move_dir != 0 && cur_move_dir != 1 && cur_move_dir != 7) {
        return cur_move_dir;
    }
    double yaw_delta = kn_nav_wrap_pi(prev_look_yaw - look_yaw);
    double wdx = -sin(want_move_yaw);
    double wdz = -cos(want_move_yaw);
    /* Match bot_move.c convention: atan2(-vz, -vx) */
    double vdir = atan2(-vz, -vx);
    double wdir = atan2(-wdz, -wdx);
    double need = kn_nav_wrap_pi(wdir - vdir);
    if (fabs(need) > 0.05 && yaw_delta * need > 0.0 &&
        fabs(yaw_delta) <= fabs(need) * 1.5) {
        return (need > 0.0) ? 2 : 6; /* MOVE_RIGHT / MOVE_LEFT */
    }
    return cur_move_dir;
}

/*
 * Local lane avoidance (ported from bot_path.c:bp_lane_ok + lane search).
 * Tries ideal heading then neighbors (alternating preferred side by `side_bias`).
 * On the ideal lane, a jumpable low obstacle with headroom sets *out_hop = 1.
 * Returns chosen move_dir [0..7], or -1 if completely boxed in.
 */
static inline int kn_nav_pick_lane(const kn_map_t *map,
                                   double px, double py, double pz,
                                   double vx, double vz,
                                   double look_yaw, double want_yaw,
                                   double reach, int on_ground,
                                   int side_bias, int *out_hop) {
    if (out_hop) *out_hop = 0;
    int ideal = kn_nav_move_code(look_yaw, want_yaw);
    if (!map || map->count <= 0) return ideal;

    static const int k_offsets_r[8] = {0, 1, -1, 2, -2, 3, -3, 4};
    static const int k_offsets_l[8] = {0, -1, 1, -2, 2, -3, 3, 4};
    const int *offsets = (side_bias & 1) ? k_offsets_l : k_offsets_r;

    for (int i = 0; i < 8; i++) {
        int code = ((ideal + offsets[i]) % 8 + 8) % 8;
        double yaw = look_yaw - (double)code * (KN_NAV_PI * 0.25);
        double dx = -sin(yaw);
        double dz = -cos(yaw);
        double lane_reach = (i == 0) ? reach : ((reach * 0.6 > 6.0) ? reach * 0.6 : 6.0);
        double low_top = 0.0, end_y = py;
        int sw = kn_nav_body_sweep(map, px, py, pz, dx, dz, lane_reach,
                                   KN_NAV_STEP + 3.0, &low_top, &end_y);
        if (sw == KN_SWEEP_CLEAR) {
            return code;
        }
        if (sw == KN_SWEEP_LOW_OBSTACLE && i == 0 && on_ground) {
            if (!kn_nav_aligned(vx, vz, dx, dz)) {
                /* Approach to align run-up before hopping. */
                return code;
            }
            double room = kn_nav_headroom(map, px + dx * lane_reach, low_top,
                                          pz + dz * lane_reach, KN_NAV_HEIGHT + 4.0);
            if (room >= KN_NAV_HEIGHT + 1.0) {
                if (out_hop) *out_hop = 1;
                return code;
            }
        }
    }
    return -1;
}

#endif /* KN_NAV_PARITY_H */
