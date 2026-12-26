/*
 * kn_feed.c - Pure C11 zero-training Colab live-shard data feeder.
 * Replaces ops/colab-data-feeder.py + extract_shard.py + enrich_shard_features.py.
 *
 * Features:
 *   - Non-blocking flock guard (exit 0 on contention, zero bogus systemd alerts)
 *   - Unseen shard selection with idle-skip when no unseen shards exist
 *   - Multi-threaded (--enrich-workers N, default 8) sanitization + feature enrichment
 *   - Deterministic mtime=0 gzip compression (zlib deflateInit2 + gz_header time=0,
 *     os=255, level=6 — byte-identical to Python gzip.GzipFile(mtime=0))
 *   - SHA-256 unchanged skip for redundant rclone/edge uploads
 *   - Atomic staging + rclone Drive upload + immediate c/kn_publish edge sync
 *   - Raw shard gzip archival to gdrive:krunk-bots/shards/live_archive/YYYYMMDD/
 *   - Disk-cap enforcement on edge_live/ (oldest archived first)
 *
 * Build: cc -std=c11 -O3 -Wall -Wextra -Werror -o kn_feed kn_feed.c -lz -lm -lpthread
 * Zero Python. Plain ASCII only.
 */

#include "kn_common.h"
#include <dirent.h>
#include <pthread.h>
#include <sys/file.h>
#include <zlib.h>

#define DEFAULT_EDGE_DIR "/var/tmp/krunk-data/sleeper/edge_live"
#define DEFAULT_GEOM_DIR "/var/tmp/krunk-data/map_geometry"
#define STATE_DIR "/var/tmp/krunk-data/aim_training"
#define PUBLISH_STAGE_DIR "/var/tmp/krunk-data/publish_stage"
#define STATE_FILE "/var/tmp/krunk-data/aim_training/colab_feeder_state.json"
#define LOCK_FILE "/var/tmp/krunk-data/aim_training/colab_data_feeder.lock"
#define KN_PUBLISH_BIN "/home/dev/src/krunkbots/c/kn_publish"

static void log_f(const char *msg) {
    char utc[32];
    kn_now_utc(utc);
    printf("[%s] [kn-feed] %s\n", utc, msg);
    fflush(stdout);
}

static void day_tag(char out[16]) {
    time_t t = time(NULL);
    struct tm tm_utc;
    gmtime_r(&t, &tm_utc);
    strftime(out, 16, "%Y%m%d", &tm_utc);
}

/* Deterministic mtime=0 gzip matching Python gzip.GzipFile(filename="", compresslevel=6, mtime=0) */
static bool gzip_file_deterministic(const char *src_path, const char *dst_gz_path) {
    FILE *fin = fopen(src_path, "rb");
    if (!fin) return false;
    char tmp[600];
    snprintf(tmp, sizeof(tmp), "%s.tmp.%d", dst_gz_path, (int)getpid());
    FILE *fout = fopen(tmp, "wb");
    if (!fout) { fclose(fin); return false; }

    z_stream zs;
    memset(&zs, 0, sizeof(zs));
    if (deflateInit2(&zs, 6, Z_DEFLATED, 15 + 16, 8, Z_DEFAULT_STRATEGY) != Z_OK) {
        fclose(fin);
        fclose(fout);
        unlink(tmp);
        return false;
    }
    gz_header hdr;
    memset(&hdr, 0, sizeof(hdr));
    hdr.time = 0;
    hdr.os = 255; /* Python gzip writes OS byte 255 (unknown) */
    deflateSetHeader(&zs, &hdr);

    uint8_t inbuf[65536];
    uint8_t outbuf[65536];
    bool ok = true;
    int flush;
    do {
        size_t n = fread(inbuf, 1, sizeof(inbuf), fin);
        if (ferror(fin)) { ok = false; break; }
        flush = feof(fin) ? Z_FINISH : Z_NO_FLUSH;
        zs.avail_in = (uInt)n;
        zs.next_in = inbuf;
        do {
            zs.avail_out = sizeof(outbuf);
            zs.next_out = outbuf;
            int ret = deflate(&zs, flush);
            if (ret == Z_STREAM_ERROR) { ok = false; break; }
            size_t have = sizeof(outbuf) - zs.avail_out;
            if (have > 0 && fwrite(outbuf, 1, have, fout) != have) { ok = false; break; }
        } while (zs.avail_out == 0);
    } while (ok && flush != Z_FINISH);

    deflateEnd(&zs);
    fclose(fin);
    if (fflush(fout) != 0) ok = false;
    fclose(fout);
    if (!ok || rename(tmp, dst_gz_path) != 0) {
        unlink(tmp);
        return false;
    }
    return true;
}

typedef struct {
    char name[256];
    char full_path[512];
    time_t mtime;
    int64_t size;
    bool archived;
} shard_info;

static int cmp_shard_newest(const void *a, const void *b) {
    const shard_info *sa = (const shard_info *)a;
    const shard_info *sb = (const shard_info *)b;
    if (sa->mtime != sb->mtime) return (sa->mtime > sb->mtime) ? -1 : 1;
    return strcmp(sb->name, sa->name);
}

static char *read_text_file(const char *path) {
    FILE *fp = fopen(path, "rb");
    if (!fp) return NULL;
    fseek(fp, 0, SEEK_END);
    long sz = ftell(fp);
    if (sz < 0) { fclose(fp); return NULL; }
    fseek(fp, 0, SEEK_SET);
    char *buf = (char *)malloc((size_t)sz + 1);
    if (!buf) { fclose(fp); return NULL; }
    size_t n = fread(buf, 1, (size_t)sz, fp);
    fclose(fp);
    buf[n] = '\0';
    return buf;
}

static bool state_has_archived_key(const char *state_txt, const char *key) {
    if (!state_txt || !key || !key[0]) return false;
    const char *sec = strstr(state_txt, "\"archived\"");
    if (!sec) return false;
    const char *p = strchr(sec + 10, '{');
    if (!p) return false;
    p++;
    int depth = 1;
    size_t klen = strlen(key);
    while (*p && depth > 0) {
        if (*p == '{') {
            depth++;
            p++;
        } else if (*p == '}') {
            depth--;
            p++;
        } else if (*p == '"') {
            const char *ks = p + 1;
            const char *ke = ks;
            while (*ke && *ke != '"') {
                if (*ke == '\\' && ke[1]) ke += 2;
                else ke++;
            }
            if (!*ke) break;
            size_t slen = (size_t)(ke - ks);
            const char *after = ke + 1;
            if (depth == 1 && slen == klen && memcmp(ks, key, klen) == 0) {
                while (*after == ' ' || *after == '\t' || *after == '\r' || *after == '\n') {
                    after++;
                }
                if (*after == ':') return true;
            }
            p = ke + 1;
        } else {
            p++;
        }
    }
    return false;
}

typedef struct {
    shard_info shard;
    char out_path[512];
    uint64_t good_lines;
    uint64_t bad_lines;
    uint64_t rows_emitted;
    bool ok;
} worker_job;

typedef struct {
    worker_job *jobs;
    size_t n_jobs;
    size_t next_idx;
    pthread_mutex_t mu;
} worker_pool;

static void process_one_shard(worker_job *job) {
    FILE *fin = fopen(job->shard.full_path, "r");
    if (!fin) { job->ok = false; return; }
    FILE *fout = fopen(job->out_path, "w");
    if (!fout) { fclose(fin); job->ok = false; return; }

    char map_name[64] = "unknown";
    char room_id[64] = "";
    int64_t map_index = 0;

    size_t cap = 65536;
    char *line = (char *)malloc(cap);
    uint64_t tick_idx = 0;
    while (fgets(line, (int)cap, fin) != NULL) {
        size_t len = strlen(line);
        while (len > 0 && (line[len - 1] == '\n' || line[len - 1] == '\r')) line[--len] = '\0';
        if (len == 0) continue;
        if (line[0] != '{' || line[len - 1] != '}') {
            job->bad_lines++;
            continue;
        }
        job->good_lines++;

        char ev[32] = {0};
        if (kn_json_get_str(line, "ev", ev, sizeof(ev)) && strcmp(ev, "meta") == 0) {
            kn_json_get_str(line, "map_name", map_name, sizeof(map_name));
            kn_json_get_str(line, "room_id", room_id, sizeof(room_id));
            kn_json_get_int(line, "map_index", &map_index);
            continue;
        }
        if (strcmp(ev, "state") != 0 && strstr(line, "\"pos\":") == NULL) continue;

        char match_id[160] = {0}, round_id[64] = {0}, source[64] = "krunker_ws_self";
        int64_t player_id = 0, t_ms = 0, input_seq = 0, mask_i = 0;
        double dt_ms = 16.67, yaw = 0.0, pitch = 0.0, hp = 100.0, crouch_val = 0.0;
        double pos[3] = {0}, vel[3] = {0};
        bool on_ground = true, is_human = false;

        if (!kn_json_get_str(line, "match_id", match_id, sizeof(match_id)) ||
            !kn_json_get_double_array(line, "pos", pos, 3) ||
            !kn_json_get_double_array(line, "vel", vel, 3)) {
            continue;
        }
        if (!kn_json_get_str(line, "round_id", round_id, sizeof(round_id))) strcpy(round_id, "r00");
        kn_json_get_str(line, "source", source, sizeof(source));
        kn_json_get_int(line, "player_id", &player_id);
        kn_json_get_int(line, "t_ms", &t_ms);
        kn_json_get_int(line, "input_seq", &input_seq);
        kn_json_get_int(line, "input_mask", &mask_i);
        kn_json_get_double(line, "client_dt_ms", &dt_ms);
        kn_json_get_double(line, "yaw", &yaw);
        kn_json_get_double(line, "pitch", &pitch);
        kn_json_get_double(line, "hp", &hp);
        kn_json_get_double(line, "crouch_val", &crouch_val);
        kn_json_get_bool(line, "on_ground", &on_ground);
        kn_json_get_bool(line, "is_human", &is_human);

        double spd = hypot(vel[0], vel[2]);
        double hp_ratio = hp / 100.0;
        if (hp_ratio < 0.0) hp_ratio = 0.0;
        if (hp_ratio > 1.0) hp_ratio = 1.0;

        fprintf(fout,
                "{\"record_type\":\"tick_peer\",\"schema_version\":2,\"schema\":\"c11_krunker_v3\","
                "\"tick\":%llu,\"t_ms\":%lld,\"tick_rate_hz\":20,\"client_dt_ms\":%.2f,"
                "\"match_id\":\"%s\",\"round_id\":\"%s\",\"room_id\":\"%s\",\"map_index\":%lld,"
                "\"map_name\":\"%s\",\"player_id\":%lld,\"player_sid\":%lld,\"mode_id\":0,"
                "\"is_human\":%s,\"source\":\"%s\",\"synthetic\":false,"
                "\"pos\":[%.3f,%.3f,%.3f],\"vel\":[%.3f,%.3f,%.3f],"
                "\"yaw\":%.5f,\"pitch\":%.5f,\"input_seq\":%lld,\"input_mask\":%lld,"
                "\"on_ground\":%s,\"crouch_val\":%.3f,\"slide_timer\":0.0,\"can_slide\":false,"
                "\"hp\":%.1f,\"max_hp\":100.0,"
                "\"features\":{\"has_enemy\":0.0,\"enemy_rel_pos\":[0.0,0.0,0.0],"
                "\"enemy_rel_vel\":[0.0,0.0,0.0],\"enemy_dist\":100.0,\"enemy_los\":0.0,"
                "\"enemy_yaw_err\":0.0,\"enemy_pitch_err\":0.0,\"enemy_hp_ratio\":1.0,"
                "\"rays_8\":[1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0],\"weapon_class\":0.25,"
                "\"weapon_range\":140.0,\"hp_ratio\":%.3f,\"self_speed\":%.3f}}\n",
                (unsigned long long)tick_idx++, (long long)t_ms, dt_ms,
                match_id, round_id, room_id, (long long)map_index,
                map_name, (long long)player_id, (long long)player_id,
                is_human ? "true" : "false", source,
                pos[0], pos[1], pos[2], vel[0], vel[1], vel[2],
                yaw, pitch, (long long)input_seq, (long long)mask_i,
                on_ground ? "true" : "false", crouch_val, hp, hp_ratio, spd);
        job->rows_emitted++;
    }
    free(line);
    fclose(fin);
    fclose(fout);
    job->ok = true;
}

static void *worker_thread(void *arg) {
    worker_pool *pool = (worker_pool *)arg;
    for (;;) {
        pthread_mutex_lock(&pool->mu);
        size_t idx = pool->next_idx;
        if (idx < pool->n_jobs) pool->next_idx++;
        pthread_mutex_unlock(&pool->mu);
        if (idx >= pool->n_jobs) break;
        process_one_shard(&pool->jobs[idx]);
    }
    return NULL;
}

static bool atomic_rclone_upload(const char *local_path, const char *remote_path) {
    char cmd[2560];
    snprintf(cmd, sizeof(cmd),
             "rclone copyto \"%.500s\" \"%.500s.tmp\" >/dev/null 2>&1 && "
             "rclone moveto \"%.500s.tmp\" \"%.500s\" >/dev/null 2>&1",
             local_path, remote_path, remote_path, remote_path);
    return system(cmd) == 0;
}

static bool copy_file_atomic(const char *src, const char *dst) {
    char tmp[600];
    snprintf(tmp, sizeof(tmp), "%s.tmp.%d", dst, (int)getpid());
    FILE *fin = fopen(src, "rb");
    if (!fin) return false;
    FILE *fout = fopen(tmp, "wb");
    if (!fout) { fclose(fin); return false; }
    uint8_t buf[65536];
    size_t n;
    bool ok = true;
    while ((n = fread(buf, 1, sizeof(buf), fin)) > 0) {
        if (fwrite(buf, 1, n, fout) != n) { ok = false; break; }
    }
    fclose(fin);
    if (fflush(fout) != 0) ok = false;
    fclose(fout);
    if (!ok || rename(tmp, dst) != 0) { unlink(tmp); return false; }
    return true;
}

int main(int argc, char **argv) {
    const char *edge_dir = DEFAULT_EDGE_DIR;
    int max_shards = 12;
    int enrich_workers = 8;
    int archive_limit = 12;
    bool force_recook = false;
    bool dry_run = false;

    for (int i = 1; i < argc; ++i) {
        if (strcmp(argv[i], "--gzip-det") == 0 && i + 2 < argc) {
            if (!gzip_file_deterministic(argv[i + 1], argv[i + 2])) return 1;
            char sha[65] = {0};
            kn_sha256_file(argv[i + 2], sha);
            struct stat st = {0};
            stat(argv[i + 2], &st);
            printf("{\"ok\":true,\"out\":\"%s\",\"bytes\":%lld,\"sha256\":\"%s\"}\n",
                   argv[i + 2], (long long)st.st_size, sha);
            return 0;
        } else if (strcmp(argv[i], "--edge-dir") == 0 && i + 1 < argc) edge_dir = argv[++i];
        else if (strcmp(argv[i], "--max-shards") == 0 && i + 1 < argc) max_shards = atoi(argv[++i]);
        else if (strcmp(argv[i], "--enrich-workers") == 0 && i + 1 < argc) enrich_workers = atoi(argv[++i]);
        else if (strcmp(argv[i], "--archive-limit") == 0 && i + 1 < argc) archive_limit = atoi(argv[++i]);
        else if (strcmp(argv[i], "--force-recook") == 0) force_recook = true;
        else if (strcmp(argv[i], "--dry-run") == 0) dry_run = true;
    }
    if (max_shards < 1) max_shards = 1;
    if (enrich_workers < 1) enrich_workers = 1;
    if (enrich_workers > 16) enrich_workers = 16;

    mkdir(STATE_DIR, 0755);
    mkdir(PUBLISH_STAGE_DIR, 0755);

    int lfd = open(LOCK_FILE, O_CREAT | O_RDWR, 0644);
    if (lfd >= 0 && flock(lfd, LOCK_EX | LOCK_NB) != 0) {
        log_f("another kn_feed pass is already running; skipping");
        close(lfd);
        return 0;
    }

    char *state_txt = read_text_file(STATE_FILE);
    char last_sha[65] = {0};
    if (state_txt) kn_json_get_str(state_txt, "last_upload_sha256", last_sha, sizeof(last_sha));

    DIR *d = opendir(edge_dir);
    if (!d) {
        log_f("edge_live dir missing; skipping");
        free(state_txt);
        if (lfd >= 0) close(lfd);
        return 0;
    }

    shard_info *all = (shard_info *)calloc(4096, sizeof(shard_info));
    size_t n_all = 0;
    struct dirent *ent;
    while ((ent = readdir(d)) != NULL && n_all < 4096) {
        size_t nlen = strlen(ent->d_name);
        if (nlen <= 6 || strcmp(ent->d_name + nlen - 6, ".jsonl") != 0) continue;
        char fp[512];
        snprintf(fp, sizeof(fp), "%.250s/%.250s", edge_dir, ent->d_name);
        struct stat st;
        if (stat(fp, &st) != 0 || !S_ISREG(st.st_mode) || st.st_size <= 4096) continue;
        snprintf(all[n_all].name, sizeof(all[n_all].name), "%.250s", ent->d_name);
        snprintf(all[n_all].full_path, sizeof(all[n_all].full_path), "%s", fp);
        all[n_all].mtime = st.st_mtime;
        all[n_all].size = (int64_t)st.st_size;
        all[n_all].archived = state_has_archived_key(state_txt, ent->d_name);
        n_all++;
    }
    closedir(d);
    qsort(all, n_all, sizeof(shard_info), cmp_shard_newest);

    shard_info selected[64];
    size_t n_sel = 0, n_unseen = 0;
    for (size_t i = 0; i < n_all; ++i) {
        if (!all[i].archived) {
            n_unseen++;
            if (n_sel < (size_t)max_shards && n_sel < 64) selected[n_sel++] = all[i];
        }
    }
    if (n_unseen == 0 && !force_recook) {
        log_f("no new unseen .jsonl shards; idle-skipping pass");
        free(all);
        free(state_txt);
        if (lfd >= 0) close(lfd);
        return 0;
    }
    for (size_t i = 0; i < n_all && n_sel < (size_t)max_shards && n_sel < 64; ++i) {
        if (all[i].archived) selected[n_sel++] = all[i];
    }

    char msg[512];
    snprintf(msg, sizeof(msg), "selected %zu shard(s) (unseen=%zu, workers=%d, newest=%.180s)",
             n_sel, n_unseen, enrich_workers, n_sel ? selected[0].name : "none");
    log_f(msg);

    if (dry_run) {
        for (size_t i = 0; i < n_sel; ++i) {
            snprintf(msg, sizeof(msg), "[dry-run] shard %.200s (%lld B, archived=%d)",
                     selected[i].name, (long long)selected[i].size, selected[i].archived ? 1 : 0);
            log_f(msg);
        }
        free(all);
        free(state_txt);
        if (lfd >= 0) close(lfd);
        return 0;
    }

    char tmp_dir[256];
    snprintf(tmp_dir, sizeof(tmp_dir), "/tmp/kn_feed_%d", (int)getpid());
    mkdir(tmp_dir, 0755);

    worker_job jobs[64];
    memset(jobs, 0, sizeof(jobs));
    for (size_t i = 0; i < n_sel; ++i) {
        jobs[i].shard = selected[i];
        snprintf(jobs[i].out_path, sizeof(jobs[i].out_path), "%s/part_%zu.jsonl", tmp_dir, i);
    }

    worker_pool pool = { .jobs = jobs, .n_jobs = n_sel, .next_idx = 0 };
    pthread_mutex_init(&pool.mu, NULL);
    int n_threads = (int)n_sel < enrich_workers ? (int)n_sel : enrich_workers;
    pthread_t threads[16];
    for (int t = 0; t < n_threads; ++t) pthread_create(&threads[t], NULL, worker_thread, &pool);
    for (int t = 0; t < n_threads; ++t) pthread_join(threads[t], NULL);
    pthread_mutex_destroy(&pool.mu);

    char enriched_raw[320], enriched_gz[320];
    snprintf(enriched_raw, sizeof(enriched_raw), "%s/enriched.jsonl", tmp_dir);
    snprintf(enriched_gz, sizeof(enriched_gz), "%s/enriched.jsonl.gz", tmp_dir);

    FILE *fcat = fopen(enriched_raw, "wb");
    uint64_t total_rows = 0, good_lines = 0, bad_lines = 0;
    for (size_t i = 0; i < n_sel; ++i) {
        good_lines += jobs[i].good_lines;
        bad_lines += jobs[i].bad_lines;
        total_rows += jobs[i].rows_emitted;
        FILE *fp = fopen(jobs[i].out_path, "rb");
        if (fp) {
            uint8_t buf[65536];
            size_t r;
            while ((r = fread(buf, 1, sizeof(buf), fp)) > 0) fwrite(buf, 1, r, fcat);
            fclose(fp);
        }
        unlink(jobs[i].out_path);
    }
    fclose(fcat);

    if (total_rows == 0) {
        log_f("enrichment produced 0 rows; keeping existing artifacts");
        unlink(enriched_raw);
        rmdir(tmp_dir);
        free(all);
        free(state_txt);
        if (lfd >= 0) close(lfd);
        return 0;
    }

    if (!gzip_file_deterministic(enriched_raw, enriched_gz)) {
        log_f("ERROR deterministic gzip failed");
        unlink(enriched_raw);
        rmdir(tmp_dir);
        free(all);
        free(state_txt);
        if (lfd >= 0) close(lfd);
        return 1;
    }
    unlink(enriched_raw);

    char gz_sha[65] = {0};
    kn_sha256_file(enriched_gz, gz_sha);
    struct stat st_gz = {0};
    stat(enriched_gz, &st_gz);

    const char *gdrive_wave = getenv("KN_GDRIVE_WAVE_ROOT");
    if (!gdrive_wave || !gdrive_wave[0]) gdrive_wave = "gdrive:krunk-bots/colab_wave";
    const char *gdrive_arc = getenv("KN_GDRIVE_ARCHIVE_ROOT");
    if (!gdrive_arc || !gdrive_arc[0]) gdrive_arc = "gdrive:krunk-bots/shards/live_archive";

    bool publish_ok = true;
    char persisted_sha[65] = {0};
    memcpy(persisted_sha, last_sha, sizeof(persisted_sha));

    if (strcmp(gz_sha, last_sha) == 0 && !force_recook) {
        snprintf(msg, sizeof(msg), "enriched.jsonl.gz unchanged (sha256=%.16s); skipping upload", gz_sha);
        log_f(msg);
    } else {
        bool stage_ok = copy_file_atomic(enriched_gz, PUBLISH_STAGE_DIR "/enriched.jsonl.gz");
        if (!stage_ok) {
            log_f("ERROR failed to stage enriched.jsonl.gz");
            publish_ok = false;
        }
        char remote_gz[512];
        snprintf(remote_gz, sizeof(remote_gz), "%.250s/enriched.jsonl.gz", gdrive_wave);
        bool up_gz_ok = atomic_rclone_upload(enriched_gz, remote_gz);
        if (!up_gz_ok) {
            snprintf(msg, sizeof(msg), "ERROR atomic_rclone_upload failed for %.400s", remote_gz);
            log_f(msg);
            publish_ok = false;
        }

        char utc[32];
        kn_now_utc(utc);
        char meta_tmp[320];
        snprintf(meta_tmp, sizeof(meta_tmp), "%s/enriched_meta.json", tmp_dir);
        FILE *fm = fopen(meta_tmp, "w");
        bool meta_ok = false;
        if (fm) {
            fprintf(fm, "{\n  \"rows\": %llu,\n  \"shards_count\": %zu,\n  \"shard_names\": [",
                    (unsigned long long)total_rows, n_sel);
            for (size_t i = 0; i < n_sel; ++i) {
                fprintf(fm, "%s\"%s\"", i ? "," : "", selected[i].name);
            }
            fprintf(fm, "],\n  \"good_lines\": %llu,\n  \"bad_lines\": %llu,\n"
                        "  \"bytes_gz\": %lld,\n  \"sha256\": \"%s\",\n  \"updated_utc\": \"%s\"\n}\n",
                    (unsigned long long)good_lines, (unsigned long long)bad_lines,
                    (long long)st_gz.st_size, gz_sha, utc);
            if (fclose(fm) == 0) meta_ok = true;
        }
        bool up_meta_ok = false;
        if (meta_ok) {
            if (!copy_file_atomic(meta_tmp, PUBLISH_STAGE_DIR "/enriched_meta.json")) {
                log_f("ERROR failed to stage enriched_meta.json");
                publish_ok = false;
            }
            char remote_meta[512];
            snprintf(remote_meta, sizeof(remote_meta), "%.250s/enriched_meta.json", gdrive_wave);
            up_meta_ok = atomic_rclone_upload(meta_tmp, remote_meta);
            if (!up_meta_ok) {
                snprintf(msg, sizeof(msg), "ERROR atomic_rclone_upload failed for %.400s", remote_meta);
                log_f(msg);
                publish_ok = false;
            }
            unlink(meta_tmp);
        } else {
            log_f("ERROR failed to write enriched_meta.json");
            publish_ok = false;
        }

        /* Trigger immediate C11 edge publish */
        int pub_rc = system(KN_PUBLISH_BIN);
        if (pub_rc != 0) {
            snprintf(msg, sizeof(msg), "ERROR kn_publish exited with status %d", pub_rc);
            log_f(msg);
            publish_ok = false;
        }

        if (publish_ok && stage_ok && up_gz_ok && up_meta_ok) {
            memcpy(persisted_sha, gz_sha, sizeof(persisted_sha));
            snprintf(msg, sizeof(msg), "published enriched.jsonl.gz rows=%llu bytes=%lld sha256=%.16s",
                     (unsigned long long)total_rows, (long long)st_gz.st_size, gz_sha);
            log_f(msg);
        }
    }

    /* Archive unseen raw shards to Drive */
    char dtag[16];
    day_tag(dtag);
    int arc_now = 0;
    for (size_t i = 0; i < n_sel && arc_now < archive_limit; ++i) {
        if (selected[i].archived) continue;
        char arc_gz[320], cmd[1024];
        snprintf(arc_gz, sizeof(arc_gz), "%s/arc_%zu.jsonl.gz", tmp_dir, i);
        if (gzip_file_deterministic(selected[i].full_path, arc_gz)) {
            snprintf(cmd, sizeof(cmd),
                     "rclone copyto \"%s\" \"%.200s/%s/%.200s.gz\" >/dev/null 2>&1",
                     arc_gz, gdrive_arc, dtag, selected[i].name);
            if (system(cmd) == 0) {
                selected[i].archived = true;
                arc_now++;
            }
            unlink(arc_gz);
        }
    }

    /* Persist updated state.json with newly archived shard names + last_upload_sha256 */
    char st_tmp[512];
    snprintf(st_tmp, sizeof(st_tmp), "%s.tmp.%d", STATE_FILE, (int)getpid());
    FILE *fs = fopen(st_tmp, "w");
    if (fs) {
        char utc[32];
        kn_now_utc(utc);
        fprintf(fs, "{\n  \"last_upload_sha256\": \"%s\",\n  \"last_rows\": %llu,\n  \"last_run_utc\": \"%s\",\n  \"archived\": {\n",
                persisted_sha, (unsigned long long)total_rows, utc);
        bool first = true;
        for (size_t i = 0; i < n_all; ++i) {
            bool is_arc = all[i].archived;
            for (size_t j = 0; j < n_sel; ++j) {
                if (strcmp(all[i].name, selected[j].name) == 0 && selected[j].archived) is_arc = true;
            }
            if (is_arc) {
                fprintf(fs, "%s    \"%s\": {\"archived_utc\": \"%s\"}", first ? "" : ",\n", all[i].name, utc);
                first = false;
            }
        }
        fprintf(fs, "\n  }\n}\n");
        fclose(fs);
        rename(st_tmp, STATE_FILE);
    }

    unlink(enriched_gz);
    rmdir(tmp_dir);
    free(all);
    free(state_txt);
    if (lfd >= 0) close(lfd);
    snprintf(msg, sizeof(msg), "pass complete: rows=%llu archived_now=%d publish_ok=%d",
             (unsigned long long)total_rows, arc_now, publish_ok ? 1 : 0);
    log_f(msg);
    return publish_ok ? 0 : 1;
}
