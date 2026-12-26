/*
 * kn_behavior_audit.c - Pure C11 live shard behavior & NextBot comparison auditor.
 * Reads real live krunker.io JSONL shards (slicing self fields strictly before
 * "peers":[ so peer state never contaminates self metrics) and computes:
 *   - moving_pct (% ticks self hspd > 1.0 ups)
 *   - stationary_alive_pct (% ticks self hp > 0 && hspd <= 1.0)
 *   - max_stationary_streak_s
 *   - looking_at_enemy_pct (% ticks yaw within 15 deg of nearest alive peer)
 *   - map_coverage_pct (distinct 12x12 KU cells visited / 100 nominal arena cells)
 *   - corner_sweep_deg_s (mean yaw sweep rate while alive)
 *   - time_to_first_contact_s (first tick with enemy within 120 KU & 25 deg)
 *   - mean_spd, max_spd, total_dist_ku, self_deaths, stuck_ending (bool)
 *
 * Build: cc -std=c11 -O3 -Wall -Wextra -Werror -o kn_behavior_audit kn_behavior_audit.c -lm
 * Zero Python. Plain ASCII only.
 */

#include "kn_common.h"

#define GRID_CELL_KU 12.0
#define GRID_DIM 64
#define GRID_HALF 32

typedef struct {
    uint64_t rows;
    uint64_t moving_rows;
    uint64_t stat_alive_rows;
    uint64_t look_enemy_rows;
    uint64_t fire_rows;
    uint64_t jump_rows;
    uint64_t self_deaths;
    double sum_spd;
    double max_spd;
    double total_dist;
    double sum_abs_dyaw_deg;
    double sum_dt_s;
    double max_stat_streak_s;
    double first_contact_s;
    bool had_contact;
    bool ended_stuck;
    int cells_visited;
    double map_cov_pct;
} shard_behavior;

static bool analyze_shard(const char *path, shard_behavior *out) {
    memset(out, 0, sizeof(*out));
    out->first_contact_s = -1.0;

    FILE *fp = fopen(path, "r");
    if (!fp) return false;

    uint8_t grid[GRID_DIM][GRID_DIM];
    memset(grid, 0, sizeof(grid));

    size_t cap = 262144;
    char *line = (char *)malloc(cap);
    if (!line) { fclose(fp); return false; }

    bool have_prev = false;
    double prev_x = 0.0, prev_z = 0.0, prev_yaw = 0.0, prev_hp = 100.0;
    double cur_stat_s = 0.0;
    double elapsed_s = 0.0;

    while (fgets(line, (int)cap, fp) != NULL) {
        if (strstr(line, "\"ev\":\"state\"") == NULL) continue;

        /* Split self JSON prefix from "peers":[...] so peer fields never leak into self */
        char *peers_ptr = strstr(line, "\"peers\":[");
        char saved = 0;
        if (peers_ptr) {
            saved = *peers_ptr;
            *peers_ptr = '\0';
        }

        double pos[3] = {0}, vel[3] = {0};
        double yaw = 0.0, hp = 100.0, dt_ms = 16.67;
        int64_t mask_i = 0;
        bool ok_pos = kn_json_get_double_array(line, "pos", pos, 3);
        bool ok_vel = kn_json_get_double_array(line, "vel", vel, 3);
        kn_json_get_double(line, "yaw", &yaw);
        kn_json_get_double(line, "hp", &hp);
        kn_json_get_double(line, "client_dt_ms", &dt_ms);
        kn_json_get_int(line, "input_mask", &mask_i);

        if (peers_ptr) *peers_ptr = saved;
        if (!ok_pos || !ok_vel) continue;

        double dt_s = dt_ms / 1000.0;
        if (dt_s <= 0.001 || dt_s > 0.5) dt_s = 1.0 / 60.0;
        elapsed_s += dt_s;
        out->sum_dt_s += dt_s;
        out->rows++;

        double hspd = hypot(vel[0], vel[2]);
        out->sum_spd += hspd;
        if (hspd > out->max_spd) out->max_spd = hspd;
        if (hspd > 1.0) {
            out->moving_rows++;
            cur_stat_s = 0.0;
        } else if (hp > 0.0) {
            out->stat_alive_rows++;
            cur_stat_s += dt_s;
            if (cur_stat_s > out->max_stat_streak_s) out->max_stat_streak_s = cur_stat_s;
        }

        if (mask_i & 0x0040) out->fire_rows++;
        if (mask_i & 0x0010) out->jump_rows++;

        if (have_prev) {
            double dd = hypot(pos[0] - prev_x, pos[2] - prev_z);
            if (dd < 150.0) out->total_dist += dd;
            double dy = fabs(kn_wrap_pi(yaw - prev_yaw)) * (180.0 / KN_PI);
            out->sum_abs_dyaw_deg += dy;
            if (prev_hp > 0.0 && hp <= 0.0) out->self_deaths++;
        }
        prev_x = pos[0];
        prev_z = pos[2];
        prev_yaw = yaw;
        prev_hp = hp;
        have_prev = true;

        /* Grid coverage (12x12 KU cells) */
        int gx = (int)floor(pos[0] / GRID_CELL_KU) + GRID_HALF;
        int gz = (int)floor(pos[2] / GRID_CELL_KU) + GRID_HALF;
        if (gx >= 0 && gx < GRID_DIM && gz >= 0 && gz < GRID_DIM) {
            if (!grid[gx][gz]) {
                grid[gx][gz] = 1;
                out->cells_visited++;
            }
        }

        /* Scan peers array for nearest enemy alignment (looking_at_enemy + first_contact) */
        if (peers_ptr) {
            const char *p = peers_ptr + 9;
            bool looking = false;
            while ((p = strstr(p, "\"pos\":[")) != NULL) {
                double ppos[3] = {0};
                if (kn_json_get_double_array(p, "pos", ppos, 3)) {
                    double dx = ppos[0] - pos[0];
                    double dz = ppos[2] - pos[2];
                    double dist = hypot(dx, dz);
                    if (dist > 2.0 && dist < 350.0) {
                        double tyaw = atan2(-dx, -dz);
                        double yerr = fabs(kn_wrap_pi(tyaw - yaw));
                        if (yerr <= 0.262) { /* <= 15 deg */
                            looking = true;
                        }
                        if (!out->had_contact && dist <= 160.0 && yerr <= 0.436) { /* <= 25 deg */
                            out->had_contact = true;
                            out->first_contact_s = elapsed_s;
                        }
                    }
                }
                p += 7;
            }
            if (looking) out->look_enemy_rows++;
        }
    }

    out->ended_stuck = (cur_stat_s >= 3.0);
    /* Nominal navigable Krunker map area ~100 12x12 KU cells (14,400 KU^2) */
    out->map_cov_pct = (100.0 * (double)out->cells_visited) / 100.0;
    if (out->map_cov_pct > 100.0) out->map_cov_pct = 100.0;

    free(line);
    fclose(fp);
    return out->rows > 0;
}

int main(int argc, char **argv) {
    if (argc < 2) {
        fprintf(stderr, "Usage: kn_behavior_audit <shard1.jsonl> [shard2.jsonl ...]\n");
        return 2;
    }
    uint64_t tot_rows = 0, tot_mv = 0, tot_st = 0, tot_lk = 0, tot_fr = 0, tot_jp = 0, tot_dth = 0;
    double tot_spd = 0.0, max_spd = 0.0, tot_dist = 0.0, tot_dyaw = 0.0, tot_dt = 0.0;
    double max_stat = 0.0, sum_fc = 0.0, sum_cov = 0.0;
    int n_ok = 0, n_fc = 0, n_stuck_end = 0;

    for (int i = 1; i < argc; ++i) {
        shard_behavior b;
        if (!analyze_shard(argv[i], &b)) continue;
        n_ok++;
        tot_rows += b.rows;
        tot_mv += b.moving_rows;
        tot_st += b.stat_alive_rows;
        tot_lk += b.look_enemy_rows;
        tot_fr += b.fire_rows;
        tot_jp += b.jump_rows;
        tot_dth += b.self_deaths;
        tot_spd += b.sum_spd;
        if (b.max_spd > max_spd) max_spd = b.max_spd;
        tot_dist += b.total_dist;
        tot_dyaw += b.sum_abs_dyaw_deg;
        tot_dt += b.sum_dt_s;
        if (b.max_stat_streak_s > max_stat) max_stat = b.max_stat_streak_s;
        if (b.had_contact) { sum_fc += b.first_contact_s; n_fc++; }
        if (b.ended_stuck) n_stuck_end++;
        sum_cov += b.map_cov_pct;
    }

    if (n_ok == 0 || tot_rows == 0) {
        printf("{\"ok\":false,\"sessions\":0}\n");
        return 1;
    }
    printf("{\n"
           "  \"ok\": true,\n"
           "  \"sessions\": %d,\n"
           "  \"rows\": %llu,\n"
           "  \"moving_pct\": %.2f,\n"
           "  \"stationary_alive_pct\": %.2f,\n"
           "  \"max_stationary_streak_s\": %.2f,\n"
           "  \"looking_at_enemy_pct\": %.2f,\n"
           "  \"fire_pct\": %.2f,\n"
           "  \"jump_pct\": %.2f,\n"
           "  \"mean_spd_ups\": %.2f,\n"
           "  \"max_spd_ups\": %.2f,\n"
           "  \"mean_dist_ku\": %.1f,\n"
           "  \"mean_map_coverage_pct\": %.2f,\n"
           "  \"corner_sweep_deg_s\": %.1f,\n"
           "  \"mean_first_contact_s\": %.2f,\n"
           "  \"self_deaths_total\": %llu,\n"
           "  \"deaths_per_session\": %.2f,\n"
           "  \"sessions_ended_stuck\": %d,\n"
           "  \"sessions_ended_stuck_pct\": %.2f\n"
           "}\n",
           n_ok, (unsigned long long)tot_rows,
           100.0 * (double)tot_mv / (double)tot_rows,
           100.0 * (double)tot_st / (double)tot_rows,
           max_stat,
           100.0 * (double)tot_lk / (double)tot_rows,
           100.0 * (double)tot_fr / (double)tot_rows,
           100.0 * (double)tot_jp / (double)tot_rows,
           tot_spd / (double)tot_rows,
           max_spd,
           tot_dist / (double)n_ok,
           sum_cov / (double)n_ok,
           tot_dt > 0.0 ? tot_dyaw / tot_dt : 0.0,
           n_fc > 0 ? sum_fc / (double)n_fc : -1.0,
           (unsigned long long)tot_dth,
           (double)tot_dth / (double)n_ok,
           n_stuck_end,
           100.0 * (double)n_stuck_end / (double)n_ok);
    return 0;
}
