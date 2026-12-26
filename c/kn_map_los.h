#ifndef KN_MAP_LOS_H
#define KN_MAP_LOS_H

/*
 * Map geometry + line of sight for the krunker.io bot policy.
 *
 * The official Krunker map JSONs are read from
 *   <assets>/maps/official/<NN>_<slug>.json
 * and turned into a flat list of axis aligned boxes.
 */

#include <stddef.h>
#include <stdint.h>

#define KN_MAP_MAX_BOXES 4096

typedef struct {
    double min_x;
    double max_x;
    double min_y;
    double max_y;
    double min_z;
    double max_z;
    /* The rotation (radians) of the box, [rx, ry, rz]. Zero for most boxes. */
    double rot[3];
    /* 1 when the box is a cylinder (prefab 48): the X and Z half extents are
     * both the smaller of the two. */
    int is_cylinder;
} kn_map_box_t;

typedef struct kn_map_bvh kn_map_bvh_t;
typedef struct kn_map_nav kn_map_nav_t;

typedef struct {
    kn_map_box_t *boxes;
    int count;
    kn_map_bvh_t *bvh;
    kn_map_nav_t *nav;
    char name[512];
} kn_map_t;

/*
 * Load a map JSON. Returns 0 on success (with at least one box), -1 on
 * failure. The caller owns the map and must call kn_map_free().
 */
int kn_map_load(const char *path, kn_map_t *map);

/* Release the map. */
void kn_map_free(kn_map_t *map);

/*
 * Is the straight line from a to b blocked by map geometry?
 * Returns 1 when blocked, 0 when clear.
 */
int kn_map_segment_blocked(const kn_map_t *map, const double a[3], const double b[3]);

/*
 * How far can we see along dir from origin? Capped at max_dist.
 * Returns max_dist when the path is clear.
 */
double kn_map_ray_distance(const kn_map_t *map, const double origin[3], const double dir[3],
                           double max_dist);

/* ------------------------------------------------------------------ */
/* Grid A* Navigation (built on map load, cached on kn_map_t)         */
/* ------------------------------------------------------------------ */

/* Build (or rebuild) the 3D-layered grid navmesh for map. Returns node count
 * (>= 0) on success, -1 on failure. */
int kn_map_nav_build(kn_map_t *map);

/* Number of walkable nodes in the cached navmesh (0 if none). */
int kn_map_nav_node_count(const kn_map_t *map);

/*
 * Find a smoothed A* path from start[3] to goal[3].
 * pen_pts is an optional array of penalized (x, y, z) stuck spots (may be NULL
 * if pen_count == 0). Writes up to max_out waypoints (feet coords) into out_pts.
 * Returns the number of waypoints written (0 if unreachable or no navmesh).
 */
int kn_map_nav_find_path(const kn_map_t *map, const double start[3], const double goal[3],
                         const double pen_pts[][3], int pen_count,
                         double out_pts[][3], int max_out);

/*
 * Pick a walkable patrol waypoint well-separated from origin[3].
 * seed provides deterministic variation across bots/refreshes.
 * Returns 1 when a waypoint is written to out_pt, 0 otherwise.
 */
int kn_map_nav_pick_patrol(const kn_map_t *map, const double origin[3], uint32_t seed,
                           double out_pt[3]);

#endif /* KN_MAP_LOS_H */
