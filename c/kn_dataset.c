/*
 * kn_dataset.c - Pure C11 dataset compiler (c11_krunker_v3 JSONL[.gz] -> KRDEMO1)
 * and leak-free match-level train/test splitter + manifest builder.
 *
 * Build: cc -std=c11 -O3 -Wall -Wextra -Werror -o kn_dataset kn_dataset.c -lz -lm
 * Zero Python. Plain ASCII only.
 */

#include "kn_common.h"
#include <zlib.h>

typedef struct {
    char match_id[160];
    char round_id[64];
    char source[64];
    char map_name[64];
    int64_t player_id;
    int64_t tick;
    int64_t input_seq;
    double client_dt_ms;
    double pos[3];
    double vel[3];
    double yaw;
    double pitch;
    int input_mask;
    bool on_ground;
    double crouch_val;
    double slide_timer;
    bool can_slide;
    double hp;
    /* features */
    double has_enemy;
    double enemy_rel_pos[3];
    double enemy_rel_vel[3];
    double enemy_dist;
    double enemy_los;
    double enemy_yaw_err;
    double enemy_pitch_err;
    double enemy_hp_ratio;
    double rays_8[8];
    double weapon_class;
    double weapon_range;
    double hp_ratio;
    double self_speed;
    bool has_hp_ratio;
} kn_row;

typedef struct {
    kn_row *items;
    size_t len;
    size_t cap;
} kn_row_vec;

static void row_vec_push(kn_row_vec *v, const kn_row *r) {
    if (v->len == v->cap) {
        size_t ncap = v->cap ? v->cap * 2 : 4096;
        kn_row *ni = (kn_row *)realloc(v->items, ncap * sizeof(kn_row));
        if (!ni) {
            fprintf(stderr, "kn_dataset: out of memory (%zu rows)\n", ncap);
            exit(1);
        }
        v->items = ni;
        v->cap = ncap;
    }
    v->items[v->len++] = *r;
}

static int cmp_row_episode(const void *a, const void *b) {
    const kn_row *ra = (const kn_row *)a;
    const kn_row *rb = (const kn_row *)b;
    int c = strcmp(ra->match_id, rb->match_id);
    if (c != 0) return c;
    c = strcmp(ra->round_id, rb->round_id);
    if (c != 0) return c;
    if (ra->player_id != rb->player_id) return (ra->player_id < rb->player_id) ? -1 : 1;
    if (ra->tick != rb->tick) return (ra->tick < rb->tick) ? -1 : 1;
    if (ra->input_seq != rb->input_seq) return (ra->input_seq < rb->input_seq) ? -1 : 1;
    return 0;
}

typedef struct {
    uint64_t total_lines;
    uint64_t valid_rows;
    uint64_t rej_malformed;
    uint64_t rej_missing_field;
    uint64_t rej_non_finite;
} kn_parse_counts;

static bool parse_row_line(const char *line, kn_row *r, kn_parse_counts *cnt) {
    memset(r, 0, sizeof(*r));
    r->client_dt_ms = 62.5;
    r->on_ground = true;
    r->hp = 100.0;
    r->enemy_dist = 100.0;
    r->enemy_hp_ratio = 1.0;
    r->weapon_range = 100.0;
    for (int i = 0; i < 8; ++i) r->rays_8[i] = 1.0;

    if (line[0] != '{') {
        cnt->rej_malformed++;
        return false;
    }
    if (!kn_json_get_str(line, "match_id", r->match_id, sizeof(r->match_id)) ||
        !kn_json_get_str(line, "round_id", r->round_id, sizeof(r->round_id)) ||
        !kn_json_get_int(line, "player_id", &r->player_id) ||
        !kn_json_get_int(line, "tick", &r->tick)) {
        cnt->rej_missing_field++;
        return false;
    }
    if (!kn_json_get_str(line, "source", r->source, sizeof(r->source))) {
        strcpy(r->source, "unknown");
    }
    if (!kn_json_get_str(line, "map_name", r->map_name, sizeof(r->map_name))) {
        strcpy(r->map_name, "unknown");
    }
    kn_json_get_int(line, "input_seq", &r->input_seq);
    kn_json_get_double(line, "client_dt_ms", &r->client_dt_ms);
    if (!kn_json_get_double_array(line, "pos", r->pos, 3) ||
        !kn_json_get_double_array(line, "vel", r->vel, 3) ||
        !kn_json_get_double(line, "yaw", &r->yaw) ||
        !kn_json_get_double(line, "pitch", &r->pitch)) {
        cnt->rej_non_finite++;
        return false;
    }
    int64_t mask_i = 0;
    if (kn_json_get_int(line, "input_mask", &mask_i)) r->input_mask = (int)mask_i;
    kn_json_get_bool(line, "on_ground", &r->on_ground);
    kn_json_get_double(line, "crouch_val", &r->crouch_val);
    kn_json_get_double(line, "slide_timer", &r->slide_timer);
    kn_json_get_bool(line, "can_slide", &r->can_slide);
    kn_json_get_double(line, "hp", &r->hp);

    const char *feat = kn_json_find_key(line, "features");
    if (feat && *feat == '{') {
        kn_json_get_double(feat, "has_enemy", &r->has_enemy);
        kn_json_get_double_array(feat, "enemy_rel_pos", r->enemy_rel_pos, 3);
        kn_json_get_double_array(feat, "enemy_rel_vel", r->enemy_rel_vel, 3);
        kn_json_get_double(feat, "enemy_dist", &r->enemy_dist);
        kn_json_get_double(feat, "enemy_los", &r->enemy_los);
        kn_json_get_double(feat, "enemy_yaw_err", &r->enemy_yaw_err);
        kn_json_get_double(feat, "enemy_pitch_err", &r->enemy_pitch_err);
        kn_json_get_double(feat, "enemy_hp_ratio", &r->enemy_hp_ratio);
        kn_json_get_double_array(feat, "rays_8", r->rays_8, 8);
        kn_json_get_double(feat, "weapon_class", &r->weapon_class);
        kn_json_get_double(feat, "weapon_range", &r->weapon_range);
        r->has_hp_ratio = kn_json_get_double(feat, "hp_ratio", &r->hp_ratio);
        kn_json_get_double(feat, "self_speed", &r->self_speed);
    }

    if (!isfinite(r->pos[0]) || !isfinite(r->pos[1]) || !isfinite(r->pos[2]) ||
        !isfinite(r->vel[0]) || !isfinite(r->vel[1]) || !isfinite(r->vel[2]) ||
        !isfinite(r->yaw) || !isfinite(r->pitch)) {
        cnt->rej_non_finite++;
        return false;
    }
    cnt->valid_rows++;
    return true;
}

static bool load_jsonl_file(const char *path, kn_row_vec *vec, kn_parse_counts *cnt) {
    gzFile gz = gzopen(path, "rb");
    if (!gz) {
        fprintf(stderr, "kn_dataset: failed to open %s: %s\n", path, strerror(errno));
        return false;
    }
    gzbuffer(gz, 131072);
    size_t cap = 65536;
    char *buf = (char *)malloc(cap);
    if (!buf) { gzclose(gz); return false; }

    while (gzgets(gz, buf, (int)cap) != NULL) {
        size_t len = strlen(buf);
        while (len > 0 && (buf[len - 1] == '\n' || buf[len - 1] == '\r')) {
            buf[--len] = '\0';
        }
        if (len == 0) continue;
        cnt->total_lines++;
        kn_row r;
        if (parse_row_line(buf, &r, cnt)) {
            row_vec_push(vec, &r);
        }
    }
    free(buf);
    gzclose(gz);
    return true;
}

static uint64_t emit_episodes_to_krdemo(FILE *fp, const kn_row *rows, size_t n) {
    uint64_t frames_written = 0;
    size_t i = 0;
    while (i < n) {
        size_t j = i + 1;
        while (j < n &&
               strcmp(rows[j].match_id, rows[i].match_id) == 0 &&
               strcmp(rows[j].round_id, rows[i].round_id) == 0 &&
               rows[j].player_id == rows[i].player_id) {
            j++;
        }
        /* Episode [i, j) */
        double air_t = 0.0;
        double ground_t = 0.0;
        double bhop_chain = 0.0;
        double strafe_phase = 0.0;
        bool prev_ground = true;
        for (size_t k = i; k < j; ++k) {
            const kn_row *r = &rows[k];
            const kn_row *nxt = &rows[(k + 1 < j) ? (k + 1) : (j - 1)];
            double dt = r->client_dt_ms / 1000.0;
            if (dt < 0.001) dt = 0.001;
            if (r->on_ground) {
                air_t = 0.0;
                ground_t += dt;
                if (ground_t > 0.25) bhop_chain = 0.0;
            } else {
                if (prev_ground) {
                    bhop_chain += 1.0;
                    if (bhop_chain > 20.0) bhop_chain = 20.0;
                }
                ground_t = 0.0;
                air_t += dt;
            }
            prev_ground = r->on_ground;
            strafe_phase = fmod(strafe_phase + dt * KN_STRAFE_PHASE_RATE, 2.0 * KN_PI);
            if (strafe_phase < 0.0) strafe_phase += 2.0 * KN_PI;

            /* High-skill combat filter: drop dead frames and idle non-combat frames. */
            if (r->hp <= 0.0) continue;
            bool perceived = (r->has_enemy != 0.0) && (r->enemy_los != 0.0);
            double hspd = hypot(r->vel[0], r->vel[2]);
            if (!perceived && hspd < 1.5 && r->input_mask == 0) continue;
            kn_feature_input fin;
            memset(&fin, 0, sizeof(fin));
            memcpy(fin.self_pos, r->pos, sizeof(fin.self_pos));
            memcpy(fin.self_vel, r->vel, sizeof(fin.self_vel));
            if (r->self_speed != 0.0) {
                fin.self_speed = r->self_speed;
                fin.has_self_speed = true;
            } else {
                fin.has_self_speed = false;
            }
            fin.on_ground = r->on_ground;
            fin.crouching = (r->crouch_val > 0.5);
            fin.slide_timer = r->slide_timer;
            fin.can_slide = r->can_slide;
            fin.ammo_ratio = 1.0;
            fin.hp_ratio = r->has_hp_ratio ? r->hp_ratio : (r->hp / 100.0);
            fin.reload_active = false;
            fin.yaw = r->yaw;
            fin.pitch = r->pitch;
            fin.has_enemy = perceived;
            if (perceived) {
                memcpy(fin.enemy_rel_pos, r->enemy_rel_pos, sizeof(fin.enemy_rel_pos));
                memcpy(fin.enemy_rel_vel, r->enemy_rel_vel, sizeof(fin.enemy_rel_vel));
                fin.enemy_dist = r->enemy_dist;
                fin.enemy_los = true;
                fin.enemy_yaw_err = r->enemy_yaw_err;
                fin.enemy_pitch_err = r->enemy_pitch_err;
                fin.enemy_hp_ratio = r->enemy_hp_ratio;
            } else {
                fin.enemy_dist = 100.0;
                fin.enemy_los = false;
                fin.enemy_hp_ratio = 1.0;
            }
            memcpy(fin.rays_8, r->rays_8, sizeof(fin.rays_8));
            fin.weapon_class = r->weapon_class;
            fin.weapon_range = r->weapon_range;
            fin.bhop_chain = bhop_chain;
            double ac = r->rays_8[0];
            if (r->rays_8[1] < ac) ac = r->rays_8[1];
            if (r->rays_8[7] < ac) ac = r->rays_8[7];
            fin.arc_clearance = ac;
            fin.air_time = air_t;
            fin.strafe_phase = strafe_phase;

            float frame[KN_FRAME_FLOATS];
            kn_build_feature_vector(&fin, frame);

            float mz = 0.0f, mx = 0.0f;
            kn_axes_from_input_mask(r->input_mask, &mz, &mx);
            double dyaw = kn_wrap_pi(nxt->yaw - r->yaw) / 0.35;
            if (dyaw < -1.0) dyaw = -1.0;
            if (dyaw > 1.0) dyaw = 1.0;
            double dpitch = (nxt->pitch - r->pitch) / 0.15;
            if (dpitch < -1.0) dpitch = -1.0;
            if (dpitch > 1.0) dpitch = 1.0;

            float *a = frame + KN_OBS_DIM;
            memset(a, 0, KN_ACT_DIM * sizeof(float));
            a[0] = mz;
            a[1] = mx;
            a[2] = (r->input_mask & 0x0010) ? 1.0f : 0.0f;
            a[3] = (r->input_mask & 0x0020) ? 1.0f : 0.0f;
            a[4] = (r->input_mask & 0x0040) ? 1.0f : 0.0f;
            a[5] = (float)dyaw;
            a[6] = (float)dpitch;
            a[7] = (r->input_mask & 0x0100) ? 1.0f : 0.0f;
            a[8] = mx;

            fwrite(frame, sizeof(float), KN_FRAME_FLOATS, fp);
            frames_written++;
        }
        i = j;
    }
    return frames_written;
}

typedef struct {
    char match_id[160];
    char source[64];
    uint64_t rows;
    bool is_test;
} match_entry;

typedef struct {
    char source[64];
    uint64_t train_rows;
    uint64_t test_rows;
    uint64_t train_matches;
    uint64_t test_matches;
} source_stat;

static int cmp_match_entry(const void *a, const void *b) {
    const match_entry *ma = (const match_entry *)a;
    const match_entry *mb = (const match_entry *)b;
    return strcmp(ma->match_id, mb->match_id);
}

static int cmd_compile_krdemo(int argc, char **argv) {
    if (argc < 2) {
        fprintf(stderr, "Usage: kn_dataset --compile-krdemo <out.krdemo> <in1.jsonl[.gz]> [in2...]\n");
        return 2;
    }
    const char *out_path = argv[0];
    char tmp_path[1024];
    snprintf(tmp_path, sizeof(tmp_path), "%s.tmp.%d", out_path, (int)getpid());
    FILE *fp = fopen(tmp_path, "wb");
    if (!fp) {
        fprintf(stderr, "kn_dataset: cannot open %s: %s\n", tmp_path, strerror(errno));
        return 1;
    }
    fwrite("KRDEMO1\0", 1, 8, fp);

    kn_parse_counts cnt = {0};
    uint64_t total_frames = 0;
    for (int f = 1; f < argc; ++f) {
        kn_row_vec vec = {0};
        if (!load_jsonl_file(argv[f], &vec, &cnt)) {
            free(vec.items);
            fclose(fp);
            unlink(tmp_path);
            return 1;
        }
        qsort(vec.items, vec.len, sizeof(kn_row), cmp_row_episode);
        total_frames += emit_episodes_to_krdemo(fp, vec.items, vec.len);
        free(vec.items);
    }
    fclose(fp);
    if (rename(tmp_path, out_path) != 0) {
        unlink(tmp_path);
        return 1;
    }
    char sha[65] = {0};
    kn_sha256_file(out_path, sha);
    struct stat st = {0};
    stat(out_path, &st);
    printf("{\"ok\":true,\"out\":\"%s\",\"bytes\":%lld,\"frames\":%llu,\"valid_rows\":%llu,\"rejected\":%llu,\"sha256\":\"%s\"}\n",
           out_path, (long long)st.st_size, (unsigned long long)total_frames,
           (unsigned long long)cnt.valid_rows,
           (unsigned long long)(cnt.rej_malformed + cnt.rej_missing_field + cnt.rej_non_finite),
           sha);
    return 0;
}

static int cmd_split_manifest(int argc, char **argv) {
    if (argc < 2) {
        fprintf(stderr, "Usage: kn_dataset --split-manifest <out_dir> <in1.jsonl[.gz]> [in2...]\n");
        return 2;
    }
    const char *out_dir = argv[0];
    mkdir(out_dir, 0755);

    kn_row_vec all = {0};
    kn_parse_counts cnt = {0};
    for (int f = 1; f < argc; ++f) {
        if (!load_jsonl_file(argv[f], &all, &cnt)) {
            free(all.items);
            return 1;
        }
    }
    qsort(all.items, all.len, sizeof(kn_row), cmp_row_episode);

    /* Collect unique matches */
    size_t m_cap = 256, m_len = 0;
    match_entry *matches = (match_entry *)calloc(m_cap, sizeof(match_entry));
    size_t i = 0;
    while (i < all.len) {
        size_t j = i + 1;
        while (j < all.len && strcmp(all.items[j].match_id, all.items[i].match_id) == 0) j++;
        if (m_len == m_cap) {
            m_cap *= 2;
            matches = (match_entry *)realloc(matches, m_cap * sizeof(match_entry));
        }
        snprintf(matches[m_len].match_id, sizeof(matches[m_len].match_id), "%s", all.items[i].match_id);
        snprintf(matches[m_len].source, sizeof(matches[m_len].source), "%s", all.items[i].source);
        matches[m_len].rows = (uint64_t)(j - i);
        uint64_t h = kn_fnv1a64(matches[m_len].match_id, strlen(matches[m_len].match_id));
        matches[m_len].is_test = ((h % 5ULL) == 0ULL);
        m_len++;
        i = j;
    }
    qsort(matches, m_len, sizeof(match_entry), cmp_match_entry);

    /* Ensure every source with >=2 matches has at least 1 train and 1 test match (still 100% match-level, 0 leakage) */
    source_stat sstats[64];
    size_t s_len = 0;
    memset(sstats, 0, sizeof(sstats));
    for (size_t m = 0; m < m_len; ++m) {
        size_t si = s_len;
        for (size_t k = 0; k < s_len; ++k) {
            if (strcmp(sstats[k].source, matches[m].source) == 0) { si = k; break; }
        }
        if (si == s_len && s_len < 64) {
            snprintf(sstats[s_len].source, sizeof(sstats[s_len].source), "%s", matches[m].source);
            s_len++;
        }
        if (matches[m].is_test) sstats[si].test_matches++;
        else sstats[si].train_matches++;
    }
    for (size_t si = 0; si < s_len; ++si) {
        if (sstats[si].train_matches + sstats[si].test_matches >= 2) {
            if (sstats[si].test_matches == 0) {
                for (size_t m = 0; m < m_len; ++m) {
                    if (strcmp(matches[m].source, sstats[si].source) == 0) {
                        matches[m].is_test = true;
                        break;
                    }
                }
            } else if (sstats[si].train_matches == 0) {
                for (size_t m = 0; m < m_len; ++m) {
                    if (strcmp(matches[m].source, sstats[si].source) == 0) {
                        matches[m].is_test = false;
                        break;
                    }
                }
            }
        }
    }

    /* Recompute per-source train/test counts */
    memset(sstats, 0, sizeof(sstats));
    s_len = 0;
    for (size_t m = 0; m < m_len; ++m) {
        size_t si = s_len;
        for (size_t k = 0; k < s_len; ++k) {
            if (strcmp(sstats[k].source, matches[m].source) == 0) { si = k; break; }
        }
        if (si == s_len && s_len < 64) {
            snprintf(sstats[s_len].source, sizeof(sstats[s_len].source), "%s", matches[m].source);
            s_len++;
        }
        if (matches[m].is_test) {
            sstats[si].test_matches++;
            sstats[si].test_rows += matches[m].rows;
        } else {
            sstats[si].train_matches++;
            sstats[si].train_rows += matches[m].rows;
        }
    }

    /* Partition rows into train and test vectors (strictly by match_id) */
    kn_row_vec train_v = {0}, test_v = {0};
    for (size_t k = 0; k < all.len; ++k) {
        match_entry key = {0};
        snprintf(key.match_id, sizeof(key.match_id), "%s", all.items[k].match_id);
        match_entry *found = (match_entry *)bsearch(&key, matches, m_len, sizeof(match_entry), cmp_match_entry);
        if (found && found->is_test) row_vec_push(&test_v, &all.items[k]);
        else row_vec_push(&train_v, &all.items[k]);
    }

    char train_path[1024], test_path[1024], man_path[1024];
    snprintf(train_path, sizeof(train_path), "%s/train_enriched.krdemo", out_dir);
    snprintf(test_path, sizeof(test_path), "%s/test_enriched.krdemo", out_dir);
    snprintf(man_path, sizeof(man_path), "%s/split_manifest.json", out_dir);

    char tmp_tr[1088], tmp_te[1088], tmp_man[1088];
    snprintf(tmp_tr, sizeof(tmp_tr), "%s.tmp.%d", train_path, (int)getpid());
    snprintf(tmp_te, sizeof(tmp_te), "%s.tmp.%d", test_path, (int)getpid());
    snprintf(tmp_man, sizeof(tmp_man), "%s.tmp.%d", man_path, (int)getpid());

    FILE *ftr = fopen(tmp_tr, "wb");
    FILE *fte = fopen(tmp_te, "wb");
    if (!ftr || !fte) {
        fprintf(stderr, "kn_dataset: failed to open output krdemo files\n");
        return 1;
    }
    fwrite("KRDEMO1\0", 1, 8, ftr);
    fwrite("KRDEMO1\0", 1, 8, fte);
    uint64_t tr_frames = emit_episodes_to_krdemo(ftr, train_v.items, train_v.len);
    uint64_t te_frames = emit_episodes_to_krdemo(fte, test_v.items, test_v.len);
    fclose(ftr);
    fclose(fte);
    rename(tmp_tr, train_path);
    rename(tmp_te, test_path);

    char tr_sha[65] = {0}, te_sha[65] = {0};
    kn_sha256_file(train_path, tr_sha);
    kn_sha256_file(test_path, te_sha);
    struct stat st_tr = {0}, st_te = {0};
    stat(train_path, &st_tr);
    stat(test_path, &st_te);

    /* Compute real match overlap between train and test match sets */
    uint64_t overlap = 0;
    uint64_t n_train_m = 0, n_test_m = 0;
    for (size_t m = 0; m < m_len; ++m) {
        if (matches[m].is_test) n_test_m++;
        else n_train_m++;
    }
    for (size_t m = 0; m < m_len; ++m) {
        if (!matches[m].is_test) continue;
        size_t lo = 0, hi = m_len;
        while (lo < hi) {
            size_t mid = lo + (hi - lo) / 2;
            int cmp = strcmp(matches[mid].match_id, matches[m].match_id);
            if (cmp < 0) lo = mid + 1;
            else hi = mid;
        }
        for (size_t k = lo; k < m_len && strcmp(matches[k].match_id, matches[m].match_id) == 0; ++k) {
            if (!matches[k].is_test) {
                overlap++;
                break;
            }
        }
    }

    char utc[32];
    kn_now_utc(utc);
    FILE *fm = fopen(tmp_man, "w");
    fprintf(fm, "{\n");
    fprintf(fm, "  \"schema\": \"krunkbots_split_manifest_v1\",\n");
    fprintf(fm, "  \"updated_utc\": \"%s\",\n", utc);
    fprintf(fm, "  \"split_policy\": \"deterministic_match_id_fnv1a64_mod5\",\n");
    fprintf(fm, "  \"overlap_matches\": %llu,\n", (unsigned long long)overlap);
    fprintf(fm, "  \"total_lines\": %llu,\n", (unsigned long long)cnt.total_lines);
    fprintf(fm, "  \"valid_rows\": %llu,\n", (unsigned long long)cnt.valid_rows);
    fprintf(fm, "  \"rejected\": {\n");
    fprintf(fm, "    \"malformed_json\": %llu,\n", (unsigned long long)cnt.rej_malformed);
    fprintf(fm, "    \"missing_required_field\": %llu,\n", (unsigned long long)cnt.rej_missing_field);
    fprintf(fm, "    \"non_finite_value\": %llu\n", (unsigned long long)cnt.rej_non_finite);
    fprintf(fm, "  },\n");
    fprintf(fm, "  \"train\": {\n");
    fprintf(fm, "    \"file\": \"train_enriched.krdemo\",\n");
    fprintf(fm, "    \"bytes\": %lld,\n", (long long)st_tr.st_size);
    fprintf(fm, "    \"sha256\": \"%s\",\n", tr_sha);
    fprintf(fm, "    \"frames\": %llu,\n", (unsigned long long)tr_frames);
    fprintf(fm, "    \"matches\": %llu\n", (unsigned long long)n_train_m);
    fprintf(fm, "  },\n");
    fprintf(fm, "  \"test\": {\n");
    fprintf(fm, "    \"file\": \"test_enriched.krdemo\",\n");
    fprintf(fm, "    \"bytes\": %lld,\n", (long long)st_te.st_size);
    fprintf(fm, "    \"sha256\": \"%s\",\n", te_sha);
    fprintf(fm, "    \"frames\": %llu,\n", (unsigned long long)te_frames);
    fprintf(fm, "    \"matches\": %llu\n", (unsigned long long)n_test_m);
    fprintf(fm, "  },\n");
    fprintf(fm, "  \"sources\": [\n");
    for (size_t si = 0; si < s_len; ++si) {
        fprintf(fm, "    {\"source\":\"%s\",\"train_rows\":%llu,\"test_rows\":%llu,\"train_matches\":%llu,\"test_matches\":%llu}%s\n",
                sstats[si].source,
                (unsigned long long)sstats[si].train_rows,
                (unsigned long long)sstats[si].test_rows,
                (unsigned long long)sstats[si].train_matches,
                (unsigned long long)sstats[si].test_matches,
                (si + 1 < s_len) ? "," : "");
    }
    fprintf(fm, "  ],\n");
    fprintf(fm, "  \"train_match_ids\": [");
    bool first = true;
    for (size_t m = 0; m < m_len; ++m) {
        if (!matches[m].is_test) {
            fprintf(fm, "%s\"%s\"", first ? "" : ",", matches[m].match_id);
            first = false;
        }
    }
    fprintf(fm, "],\n");
    fprintf(fm, "  \"test_match_ids\": [");
    first = true;
    for (size_t m = 0; m < m_len; ++m) {
        if (matches[m].is_test) {
            fprintf(fm, "%s\"%s\"", first ? "" : ",", matches[m].match_id);
            first = false;
        }
    }
    fprintf(fm, "]\n}\n");
    fclose(fm);
    rename(tmp_man, man_path);

    printf("split_manifest ok: train=%llu frames (%llu matches, sha256=%.16s) test=%llu frames (%llu matches, sha256=%.16s) overlap=%llu\n",
           (unsigned long long)tr_frames, (unsigned long long)n_train_m, tr_sha,
           (unsigned long long)te_frames, (unsigned long long)n_test_m, te_sha,
           (unsigned long long)overlap);

    free(all.items);
    free(train_v.items);
    free(test_v.items);
    free(matches);
    return 0;
}

int main(int argc, char **argv) {
    if (argc < 2) {
        fprintf(stderr, "Usage:\n"
                        "  kn_dataset --compile-krdemo <out.krdemo> <in1.jsonl[.gz]> [in2...]\n"
                        "  kn_dataset --split-manifest <out_dir> <in1.jsonl[.gz]> [in2...]\n");
        return 2;
    }
    if (strcmp(argv[1], "--compile-krdemo") == 0) {
        return cmd_compile_krdemo(argc - 2, argv + 2);
    }
    if (strcmp(argv[1], "--split-manifest") == 0) {
        return cmd_split_manifest(argc - 2, argv + 2);
    }
    fprintf(stderr, "kn_dataset: unknown mode %s\n", argv[1]);
    return 2;
}
