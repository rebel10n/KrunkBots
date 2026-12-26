/*
 * kn_scrape.c - Pure C11 CS2 demo scraper, Rust demoparser v0.42.2 driver,
 * aggregator, KRDEMO1 builder, and atomic edge publisher.
 * Replaces ops/cs2_demo_scraper.py with zero Python dependency.
 *
 * Build: cc -std=c11 -O3 -Wall -Wextra -Werror -o kn_scrape kn_scrape.c -lz -lm
 * Plain ASCII only.
 */

#include "kn_common.h"
#include <dirent.h>
#include <strings.h>
#include <sys/file.h>
#include <zlib.h>

#define DATA_ROOT "/var/tmp/krunk-data/cs2"
#define TMP_DIR "/var/tmp/krunk-data/cs2/tmp"
#define PARSED_DIR "/var/tmp/krunk-data/cs2/parsed"
#define PUBLISH_DIR "/var/tmp/krunk-data/cs2/publish"
#define LOCK_FILE "/var/tmp/krunk-data/cs2/kn_scrape.lock"
#define DEM_DUMP_BIN "/home/dev/src/krunkbots/ops/cs2_dem_dump/target/release/cs2-dem-dump"
#define KN_DATASET_BIN "/home/dev/src/krunkbots/c/kn_dataset"
#define KN_PUBLISH_BIN "/home/dev/src/krunkbots/c/kn_publish"

typedef struct {
    char repo[128];
    char subdir[128];
    char source_tag[64];
} hf_source;

static const hf_source KNOWN_SOURCES[] = {
    {"aldigobbler/cs2demos", "", "cs2_hltv_hf"},
    {"Vasy7777/cs2-demo-archive", "complete", "cs2_archive_hf"},
    {"EinWWW/CSGO2DEMO", "", "cs2_einwww_hf"},
    {"dkmgaming/cs2-demos", "demos", "cs2_dkmgaming_hf"},
};

typedef struct {
    char match_id[160];
    char repo[128];
    char rel_path[256];
    char filename[160];
    char url[512];
    char source_tag[64];
    int64_t size_bytes;
    bool is_bz2;
} dem_cand;

static void log_s(const char *msg) {
    char utc[32];
    kn_now_utc(utc);
    printf("[%s] [kn-scrape] %s\n", utc, msg);
    fflush(stdout);
}

static void safe_match_id(const char *repo, const char *rel_path, char *out, size_t out_sz) {
    char raw[512];
    snprintf(raw, sizeof(raw), "%.120s__%.255s", repo, rel_path);
    size_t j = 0;
    for (size_t i = 0; raw[i] && j + 1 < out_sz && j < 120; ++i) {
        char c = raw[i];
        if (c == '/') {
            if (j + 2 < out_sz && j + 2 <= 120) { out[j++] = '_'; out[j++] = '_'; }
        } else if (isalnum((unsigned char)c) || c == '_' || c == '.' || c == '-') {
            out[j++] = c;
        } else {
            out[j++] = '_';
        }
    }
    out[j] = '\0';
}

static int cmp_cand_size(const void *a, const void *b) {
    const dem_cand *ca = (const dem_cand *)a;
    const dem_cand *cb = (const dem_cand *)b;
    if (ca->size_bytes != cb->size_bytes) return (ca->size_bytes < cb->size_bytes) ? -1 : 1;
    return strcmp(ca->match_id, cb->match_id);
}

static int cmp_str_ptr(const void *a, const void *b) {
    return strcmp(*(const char *const *)a, *(const char *const *)b);
}

static size_t discover_hf_demos(int64_t min_bytes, int64_t max_bytes,
                                dem_cand *out, size_t max_out) {
    size_t count = 0;
    size_t n_src = sizeof(KNOWN_SOURCES) / sizeof(KNOWN_SOURCES[0]);
    for (size_t s = 0; s < n_src && count < max_out; ++s) {
        char url[512];
        if (KNOWN_SOURCES[s].subdir[0]) {
            snprintf(url, sizeof(url), "https://huggingface.co/api/datasets/%.120s/tree/main/%.120s",
                     KNOWN_SOURCES[s].repo, KNOWN_SOURCES[s].subdir);
        } else {
            snprintf(url, sizeof(url), "https://huggingface.co/api/datasets/%.120s/tree/main",
                     KNOWN_SOURCES[s].repo);
        }
        char cmd[768];
        snprintf(cmd, sizeof(cmd), "curl -sS -m 20 -A \"KrunkBotsC11Scraper/1.0\" \"%s\"", url);
        FILE *pp = popen(cmd, "r");
        if (!pp) continue;
        size_t cap = 65536, len = 0;
        char *buf = (char *)malloc(cap);
        size_t r;
        while ((r = fread(buf + len, 1, cap - len - 1, pp)) > 0) {
            len += r;
            if (len + 4096 >= cap) { cap *= 2; buf = (char *)realloc(buf, cap); }
        }
        buf[len] = '\0';
        pclose(pp);

        const char *p = buf;
        while ((p = strstr(p, "\"type\":\"file\"")) != NULL && count < max_out) {
            /* Scan strictly within this JSON object (up to next "type":) */
            const char *next_obj = strstr(p + 13, "\"type\":");
            const char *obj_end = next_obj ? next_obj : (buf + len);
            size_t obj_len = (size_t)(obj_end - p);
            char obj_tmp[4096];
            char *obj_buf = obj_tmp;
            if (obj_len >= sizeof(obj_tmp)) {
                obj_buf = (char *)malloc(obj_len + 1);
                if (!obj_buf) break;
            }
            memcpy(obj_buf, p, obj_len);
            obj_buf[obj_len] = '\0';

            char path[256] = {0};
            int64_t sz = 0;
            if (kn_json_get_str(obj_buf, "path", path, sizeof(path)) &&
                kn_json_get_int(obj_buf, "size", &sz)) {
                size_t plen = strlen(path);
                bool is_dem = (plen > 4 && strcasecmp(path + plen - 4, ".dem") == 0);
                bool is_bz2 = (plen > 8 && strcasecmp(path + plen - 8, ".dem.bz2") == 0);
                if ((is_dem || is_bz2) && sz >= min_bytes && sz <= max_bytes) {
                    dem_cand *c = &out[count];
                    memset(c, 0, sizeof(*c));
                    safe_match_id(KNOWN_SOURCES[s].repo, path, c->match_id, sizeof(c->match_id));
                    snprintf(c->repo, sizeof(c->repo), "%.120s", KNOWN_SOURCES[s].repo);
                    snprintf(c->rel_path, sizeof(c->rel_path), "%.250s", path);
                    const char *bn = strrchr(path, '/');
                    snprintf(c->filename, sizeof(c->filename), "%.155s", bn ? bn + 1 : path);
                    snprintf(c->url, sizeof(c->url), "https://huggingface.co/datasets/%.120s/resolve/main/%.250s",
                             KNOWN_SOURCES[s].repo, path);
                    snprintf(c->source_tag, sizeof(c->source_tag), "%.60s", KNOWN_SOURCES[s].source_tag);
                    c->size_bytes = sz;
                    c->is_bz2 = is_bz2;
                    count++;
                }
            }
            if (obj_buf != obj_tmp) free(obj_buf);
            p += 13;
        }
        free(buf);
    }
    qsort(out, count, sizeof(dem_cand), cmp_cand_size);
    return count;
}

static bool gzip_file(const char *src_path, const char *dst_gz_path) {
    FILE *fin = fopen(src_path, "rb");
    if (!fin) return false;
    char tmp[600];
    snprintf(tmp, sizeof(tmp), "%s.tmp.%d", dst_gz_path, (int)getpid());
    gzFile gz = gzopen(tmp, "wb6");
    if (!gz) { fclose(fin); return false; }
    uint8_t buf[65536];
    size_t n;
    while ((n = fread(buf, 1, sizeof(buf), fin)) > 0) {
        if (gzwrite(gz, buf, (unsigned)n) != (int)n) {
            gzclose(gz);
            fclose(fin);
            unlink(tmp);
            return false;
        }
    }
    fclose(fin);
    if (gzclose(gz) != Z_OK) {
        unlink(tmp);
        return false;
    }
    return rename(tmp, dst_gz_path) == 0;
}

static int merge_parsed_matches(const char *out_dir, bool skip_publish) {
    mkdir(out_dir, 0755);
    DIR *d = opendir(PARSED_DIR);
    if (!d) {
        fprintf(stderr, "kn_scrape: cannot open %s\n", PARSED_DIR);
        return 1;
    }
    char *mnames[512];
    size_t nm = 0;
    struct dirent *ent;
    while ((ent = readdir(d)) != NULL && nm < 512) {
        if (ent->d_name[0] == '.') continue;
        char gz_p[512], st_p[512];
        snprintf(gz_p, sizeof(gz_p), "%s/%s/enriched.jsonl.gz", PARSED_DIR, ent->d_name);
        snprintf(st_p, sizeof(st_p), "%s/%s/stats.json", PARSED_DIR, ent->d_name);
        if (access(gz_p, R_OK) == 0 && access(st_p, R_OK) == 0) {
            mnames[nm++] = strdup(ent->d_name);
        }
    }
    closedir(d);
    if (nm == 0) {
        log_s("no parsed matches to merge");
        return 0;
    }
    qsort(mnames, nm, sizeof(char *), cmp_str_ptr);

    char merged_gz[512], merged_krdemo[512], meta_path[512];
    snprintf(merged_gz, sizeof(merged_gz), "%s/cs2_enriched.jsonl.gz", out_dir);
    snprintf(merged_krdemo, sizeof(merged_krdemo), "%s/cs2_enriched.krdemo", out_dir);
    snprintf(meta_path, sizeof(meta_path), "%s/cs2_meta.json", out_dir);

    /* 1. Stream-merge all per-match enriched.jsonl.gz into cs2_enriched.jsonl.gz */
    char tmp_gz[600];
    snprintf(tmp_gz, sizeof(tmp_gz), "%s.tmp.%d", merged_gz, (int)getpid());
    gzFile fout = gzopen(tmp_gz, "wb6");
    if (!fout) return 1;
    uint64_t total_rows = 0;
    char *line = (char *)malloc(65536);
    for (size_t i = 0; i < nm; ++i) {
        char in_gz[512];
        snprintf(in_gz, sizeof(in_gz), "%s/%s/enriched.jsonl.gz", PARSED_DIR, mnames[i]);
        gzFile fin = gzopen(in_gz, "rb");
        if (!fin) continue;
        while (gzgets(fin, line, 65536) != NULL) {
            size_t l = strlen(line);
            if (l == 0) continue;
            gzwrite(fout, line, (unsigned)l);
            total_rows++;
        }
        gzclose(fin);
    }
    free(line);
    gzclose(fout);
    rename(tmp_gz, merged_gz);

    /* 2. Build BYTE-IDENTICAL KRDEMO1 via kn_dataset --compile-krdemo */
    size_t cmd_cap = 16384 + nm * 300;
    char *cmd = (char *)malloc(cmd_cap);
    size_t pos = (size_t)snprintf(cmd, cmd_cap, "%s --compile-krdemo \"%s\"", KN_DATASET_BIN, merged_krdemo);
    for (size_t i = 0; i < nm; ++i) {
        pos += (size_t)snprintf(cmd + pos, cmd_cap - pos, " \"%s/%s/enriched.jsonl.gz\"", PARSED_DIR, mnames[i]);
    }
    int rc = system(cmd);
    free(cmd);
    if (rc != 0) {
        fprintf(stderr, "kn_scrape: kn_dataset compile failed rc=%d\n", rc);
        for (size_t i = 0; i < nm; ++i) free(mnames[i]);
        return 1;
    }

    /* 3. Write cs2_meta.json with real sha256 + byte sizes */
    char gz_sha[65] = {0}, kr_sha[65] = {0}, utc[32];
    kn_sha256_file(merged_gz, gz_sha);
    kn_sha256_file(merged_krdemo, kr_sha);
    kn_now_utc(utc);
    struct stat st_gz = {0}, st_kr = {0};
    stat(merged_gz, &st_gz);
    stat(merged_krdemo, &st_kr);

    char tmp_meta[600];
    snprintf(tmp_meta, sizeof(tmp_meta), "%s.tmp.%d", meta_path, (int)getpid());
    FILE *fm = fopen(tmp_meta, "w");
    fprintf(fm, "{\n");
    fprintf(fm, "  \"schema\": \"cs2_dataset_meta_v1\",\n");
    fprintf(fm, "  \"updated_utc\": \"%s\",\n", utc);
    fprintf(fm, "  \"parser\": \"cs2-dem-dump (Rust LaihoE/demoparser v0.42.2) + kn_scrape (C11)\",\n");
    fprintf(fm, "  \"matches_count\": %zu,\n", nm);
    fprintf(fm, "  \"rows\": %llu,\n", (unsigned long long)total_rows);
    fprintf(fm, "  \"krdemo_frames\": %llu,\n", (unsigned long long)(st_kr.st_size > 8 ? (st_kr.st_size - 8) / KN_FRAME_BYTES : 0));
    fprintf(fm, "  \"artifacts\": {\n");
    fprintf(fm, "    \"cs2_enriched.jsonl.gz\": {\"bytes\": %lld, \"sha256\": \"%s\"},\n", (long long)st_gz.st_size, gz_sha);
    fprintf(fm, "    \"cs2_enriched.krdemo\": {\"bytes\": %lld, \"sha256\": \"%s\"}\n", (long long)st_kr.st_size, kr_sha);
    fprintf(fm, "  }\n}\n");
    fclose(fm);
    rename(tmp_meta, meta_path);

    char msg[512];
    snprintf(msg, sizeof(msg), "merged %zu matches: rows=%llu krdemo=%lld B (sha256=%.16s)",
             nm, (unsigned long long)total_rows, (long long)st_kr.st_size, kr_sha);
    log_s(msg);

    if (!skip_publish) {
        char pcmd[2048];
        snprintf(pcmd, sizeof(pcmd),
                 "%s --file \"%s:cs2_enriched.jsonl.gz\" --file \"%s:cs2_enriched.krdemo\" --file \"%s:cs2_meta.json\"",
                 KN_PUBLISH_BIN, merged_gz, merged_krdemo, meta_path);
        (void)system(pcmd);
    }

    for (size_t i = 0; i < nm; ++i) free(mnames[i]);
    return 0;
}

int main(int argc, char **argv) {
    int max_demos = 3;
    int64_t min_mb = 5;
    int64_t max_mb = 250;
    int tick_stride = 4;
    bool dry_run = false;
    bool merge_only = false;
    bool skip_archive = false;
    bool skip_publish = false;
    const char *out_dir = PUBLISH_DIR;

    for (int i = 1; i < argc; ++i) {
        if (strcmp(argv[i], "--max-demos") == 0 && i + 1 < argc) max_demos = atoi(argv[++i]);
        else if (strcmp(argv[i], "--min-file-mb") == 0 && i + 1 < argc) min_mb = atoll(argv[++i]);
        else if (strcmp(argv[i], "--max-file-mb") == 0 && i + 1 < argc) max_mb = atoll(argv[++i]);
        else if (strcmp(argv[i], "--tick-stride") == 0 && i + 1 < argc) tick_stride = atoi(argv[++i]);
        else if (strcmp(argv[i], "--out-dir") == 0 && i + 1 < argc) out_dir = argv[++i];
        else if (strcmp(argv[i], "--dry-run") == 0) dry_run = true;
        else if (strcmp(argv[i], "--merge-only") == 0) merge_only = true;
        else if (strcmp(argv[i], "--skip-archive") == 0) skip_archive = true;
        else if (strcmp(argv[i], "--skip-publish") == 0) skip_publish = true;
    }

    mkdir(DATA_ROOT, 0755);
    mkdir(TMP_DIR, 0755);
    mkdir(PARSED_DIR, 0755);
    mkdir(PUBLISH_DIR, 0755);

    if (merge_only) {
        return merge_parsed_matches(out_dir, skip_publish);
    }

    int lfd = open(LOCK_FILE, O_CREAT | O_RDWR, 0644);
    if (lfd >= 0 && flock(lfd, LOCK_EX | LOCK_NB) != 0) {
        log_s("another kn_scrape pass is already running; skipping");
        close(lfd);
        return 0;
    }

    dem_cand *cands = (dem_cand *)calloc(1024, sizeof(dem_cand));
    size_t n_cands = discover_hf_demos(min_mb * 1024LL * 1024LL, max_mb * 1024LL * 1024LL, cands, 1024);

    char msg[512];
    snprintf(msg, sizeof(msg), "discovered %zu candidate CS2 demos across %zu HF sources (%lld-%lld MB)",
             n_cands, sizeof(KNOWN_SOURCES) / sizeof(KNOWN_SOURCES[0]),
             (long long)min_mb, (long long)max_mb);
    log_s(msg);

    int processed = 0;
    for (size_t i = 0; i < n_cands && processed < max_demos; ++i) {
        char mdir[512], gz_check[560];
        snprintf(mdir, sizeof(mdir), "%s/%s", PARSED_DIR, cands[i].match_id);
        snprintf(gz_check, sizeof(gz_check), "%s/enriched.jsonl.gz", mdir);
        if (access(gz_check, R_OK) == 0) continue;

        if (dry_run) {
            snprintf(msg, sizeof(msg), "[dry-run] %s (%lld B, %s) -> %.220s",
                     cands[i].match_id, (long long)cands[i].size_bytes, cands[i].source_tag, cands[i].url);
            log_s(msg);
            processed++;
            continue;
        }

        char dl_path[512], dem_path[512], cmd[2048];
        snprintf(dl_path, sizeof(dl_path), "%s/%s", TMP_DIR, cands[i].filename);
        snprintf(msg, sizeof(msg), "downloading %s (%lld B) from %.220s",
                 cands[i].match_id, (long long)cands[i].size_bytes, cands[i].url);
        log_s(msg);

        snprintf(cmd, sizeof(cmd),
                 "curl -sSfL -m 180 --max-filesize %lld -A \"KrunkBotsC11Scraper/1.0\" -o \"%s\" \"%s\"",
                 (long long)(max_mb * 1024LL * 1024LL), dl_path, cands[i].url);
        if (system(cmd) != 0 || access(dl_path, R_OK) != 0) {
            unlink(dl_path);
            continue;
        }

        if (cands[i].is_bz2) {
            snprintf(dem_path, sizeof(dem_path), "%s/%s.dem", TMP_DIR, cands[i].match_id);
            snprintf(cmd, sizeof(cmd), "bzip2 -dc \"%s\" > \"%s\"", dl_path, dem_path);
            int brc = system(cmd);
            unlink(dl_path);
            if (brc != 0) { unlink(dem_path); continue; }
        } else {
            snprintf(dem_path, sizeof(dem_path), "%s", dl_path);
        }

        /* Verify PBDEMS2\0 magic */
        FILE *fchk = fopen(dem_path, "rb");
        char magic[8] = {0};
        if (!fchk || fread(magic, 1, 8, fchk) != 8 || memcmp(magic, "PBDEMS2\0", 8) != 0) {
            if (fchk) fclose(fchk);
            unlink(dem_path);
            continue;
        }
        fclose(fchk);

        char dem_sha[65] = {0};
        kn_sha256_file(dem_path, dem_sha);
        mkdir(mdir, 0755);

        char raw_jsonl[560], stats_path[560];
        snprintf(raw_jsonl, sizeof(raw_jsonl), "%s/enriched.jsonl", mdir);
        snprintf(stats_path, sizeof(stats_path), "%s/stats.json", mdir);

        snprintf(cmd, sizeof(cmd),
                 "%s --input \"%s\" --match-id \"%s\" --source \"%s\" --out-jsonl \"%s\" --out-stats \"%s\" --tick-stride %d",
                 DEM_DUMP_BIN, dem_path, cands[i].match_id, cands[i].source_tag, raw_jsonl, stats_path, tick_stride);
        if (system(cmd) != 0 || !gzip_file(raw_jsonl, gz_check)) {
            unlink(raw_jsonl);
            unlink(stats_path);
            unlink(dem_path);
            continue;
        }
        unlink(raw_jsonl);

        if (!skip_archive) {
            snprintf(cmd, sizeof(cmd),
                     "rclone copyto \"%s\" \"gdrive:krunk-bots/cs2_demos/%s/%s\" >/dev/null 2>&1",
                     dem_path, cands[i].match_id, cands[i].filename);
            (void)system(cmd);
        }
        unlink(dem_path);

        snprintf(msg, sizeof(msg), "parsed %s (source=%s sha256=%.16s) via Rust demoparser v0.42.2",
                 cands[i].match_id, cands[i].source_tag, dem_sha);
        log_s(msg);
        processed++;
    }

    free(cands);
    int rc = dry_run ? 0 : merge_parsed_matches(out_dir, skip_publish);
    if (lfd >= 0) close(lfd);
    return rc;
}
