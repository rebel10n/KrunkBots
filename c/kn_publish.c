/*
 * kn_publish.c - Pure C11 atomic dataset publisher to edge:/var/lib/krunkbots/data/
 * Replaces ops/krunkbots-data-publish.py with zero Python dependency.
 *
 * Build: cc -std=c11 -O3 -Wall -Wextra -Werror -o kn_publish kn_publish.c -lm
 * Plain ASCII only.
 */

#include "kn_common.h"
#include <dirent.h>

#define MAX_ARTIFACTS   256
#define MAX_REMOTE_SHAS 512

typedef struct {
    char remote_name[128];
    char local_path[512];
    char local_sha[65];
    long long size_bytes;
} pub_artifact;

typedef struct {
    char name[128];
    char sha[65];
} remote_entry;

static void log_msg(const char *msg) {
    char utc[32];
    kn_now_utc(utc);
    printf("[%s] [kn-publish] %s\n", utc, msg);
    fflush(stdout);
}

static bool file_exists_nonempty(const char *path, long long *sz_out) {
    struct stat st;
    if (stat(path, &st) != 0 || !S_ISREG(st.st_mode) || st.st_size <= 0) return false;
    if (sz_out) *sz_out = (long long)st.st_size;
    return true;
}

static size_t fetch_remote_shas(const char *edge_host, const char *edge_dir,
                                remote_entry *out, size_t max_out) {
    char cmd[1024];
    snprintf(cmd, sizeof(cmd),
             "ssh -o BatchMode=yes -o ConnectTimeout=10 %s "
             "\"mkdir -p %s && cd %s && sha256sum * 2>/dev/null || true\"",
             edge_host, edge_dir, edge_dir);
    FILE *pp = popen(cmd, "r");
    if (!pp) return 0;
    size_t n = 0;
    char line[512];
    while (fgets(line, sizeof(line), pp) && n < max_out) {
        char sha[128], name[127];
        if (sscanf(line, "%64s %126s", sha, name) == 2 && strlen(sha) == 64) {
            const char *clean = (name[0] == '*') ? (name + 1) : name;
            snprintf(out[n].name, sizeof(out[n].name), "%s", clean);
            snprintf(out[n].sha, sizeof(out[n].sha), "%s", sha);
            n++;
        }
    }
    pclose(pp);
    return n;
}

static bool atomic_push_edge(const char *edge_host, const char *edge_dir,
                             const pub_artifact *a) {
    char tmp_remote[512], dst_remote[512], cmd[4096];
    snprintf(tmp_remote, sizeof(tmp_remote), "%s/.%s.tmp.%d", edge_dir, a->remote_name, (int)getpid());
    snprintf(dst_remote, sizeof(dst_remote), "%s/%s", edge_dir, a->remote_name);

    snprintf(cmd, sizeof(cmd),
             "scp -q -o BatchMode=yes -o ConnectTimeout=10 \"%s\" \"%s:%s\"",
             a->local_path, edge_host, tmp_remote);
    if (system(cmd) != 0) {
        fprintf(stderr, "kn_publish: scp failed for %s\n", a->remote_name);
        return false;
    }

    snprintf(cmd, sizeof(cmd),
             "ssh -o BatchMode=yes -o ConnectTimeout=10 %s "
             "\"chmod 644 %s && mv -f %s %s && sha256sum %s\"",
             edge_host, tmp_remote, tmp_remote, dst_remote, dst_remote);
    FILE *pp = popen(cmd, "r");
    if (!pp) return false;
    char got_sha[128] = {0};
    if (fscanf(pp, "%64s", got_sha) != 1) got_sha[0] = '\0';
    int rc = pclose(pp);
    if (rc != 0 || strcmp(got_sha, a->local_sha) != 0) {
        fprintf(stderr, "kn_publish: SHA256 mismatch for %s (local=%s remote=%s)\n",
                a->remote_name, a->local_sha, got_sha);
        return false;
    }
    char msg[1024];
    snprintf(msg, sizeof(msg), "published %s:%s (%lld B, sha256=%.16s)",
             edge_host, dst_remote, a->size_bytes, got_sha);
    log_msg(msg);
    return true;
}

static bool find_latest_dagger(const char *train_root, char *out_path, size_t out_sz) {
    time_t best_mtime = 0;
    char best[512] = {0};
    char direct[512];
    snprintf(direct, sizeof(direct), "%s/dagger.krdemo", train_root);
    struct stat st;
    if (stat(direct, &st) == 0 && S_ISREG(st.st_mode) && st.st_size > 0) {
        best_mtime = st.st_mtime;
        snprintf(best, sizeof(best), "%s", direct);
    }
    DIR *d = opendir(train_root);
    if (d) {
        struct dirent *ent;
        while ((ent = readdir(d)) != NULL) {
            if (ent->d_name[0] == '.') continue;
            char cand[512];
            snprintf(cand, sizeof(cand), "%s/%s/dagger.krdemo", train_root, ent->d_name);
            if (stat(cand, &st) == 0 && S_ISREG(st.st_mode) && st.st_size > 0) {
                if (st.st_mtime > best_mtime) {
                    best_mtime = st.st_mtime;
                    snprintf(best, sizeof(best), "%s", cand);
                }
            }
        }
        closedir(d);
    }
    if (!best[0]) return false;
    snprintf(out_path, out_sz, "%s", best);
    return true;
}

int main(int argc, char **argv) {
    const char *edge_host = getenv("KN_EDGE_HOST");
    if (!edge_host || !edge_host[0]) edge_host = "edge";
    const char *edge_dir = getenv("KN_EDGE_DATA_DIR");
    if (!edge_dir || !edge_dir[0]) edge_dir = "/var/lib/krunkbots/data";

    bool dry_run = false;
    pub_artifact arts[MAX_ARTIFACTS];
    size_t n_arts = 0;

    for (int i = 1; i < argc; ++i) {
        if (strcmp(argv[i], "--dry-run") == 0) {
            dry_run = true;
        } else if (strcmp(argv[i], "--file") == 0 && i + 1 < argc) {
            const char *spec = argv[++i];
            const char *colon = strchr(spec, ':');
            if (colon && n_arts < MAX_ARTIFACTS) {
                size_t lplen = (size_t)(colon - spec);
                if (lplen >= sizeof(arts[n_arts].local_path)) lplen = sizeof(arts[n_arts].local_path) - 1;
                memcpy(arts[n_arts].local_path, spec, lplen);
                arts[n_arts].local_path[lplen] = '\0';
                snprintf(arts[n_arts].remote_name, sizeof(arts[n_arts].remote_name), "%s", colon + 1);
                if (file_exists_nonempty(arts[n_arts].local_path, &arts[n_arts].size_bytes) &&
                    kn_sha256_file(arts[n_arts].local_path, arts[n_arts].local_sha)) {
                    n_arts++;
                }
            }
        }
    }

    /* Default canonical dataset artifacts if no --file overrides given */
    if (n_arts == 0) {
        const struct { const char *local; const char *remote; } defaults[] = {
            {"/var/tmp/krunk-data/publish_stage/enriched.jsonl.gz", "enriched.jsonl.gz"},
            {"/var/tmp/krunk-data/publish_stage/enriched_meta.json", "enriched_meta.json"},
            {"/var/tmp/krunk-data/aim_training/champion.krbot", "champion.krbot"},
            {"/var/tmp/krunk-data/aim_training/champion.json", "champion.json"},
            {"/var/tmp/krunk-data/player_skill_profiles.json", "player_skill_profiles.json"},
            {"/var/tmp/krunk-data/publish_stage/split_manifest.json", "split_manifest.json"},
            {"/var/tmp/krunk-data/publish_stage/train_enriched.krdemo", "train_enriched.krdemo"},
            {"/var/tmp/krunk-data/publish_stage/test_enriched.krdemo", "test_enriched.krdemo"},
        };
        for (size_t i = 0; i < sizeof(defaults) / sizeof(defaults[0]); ++i) {
            if (n_arts < MAX_ARTIFACTS &&
                file_exists_nonempty(defaults[i].local, &arts[n_arts].size_bytes) &&
                kn_sha256_file(defaults[i].local, arts[n_arts].local_sha)) {
                snprintf(arts[n_arts].local_path, sizeof(arts[n_arts].local_path), "%s", defaults[i].local);
                snprintf(arts[n_arts].remote_name, sizeof(arts[n_arts].remote_name), "%s", defaults[i].remote);
                n_arts++;
            }
        }
        char dagger_path[512];
        if (n_arts < MAX_ARTIFACTS &&
            find_latest_dagger("/var/tmp/krunk-data/aim_training", dagger_path, sizeof(dagger_path)) &&
            file_exists_nonempty(dagger_path, &arts[n_arts].size_bytes) &&
            kn_sha256_file(dagger_path, arts[n_arts].local_sha)) {
            snprintf(arts[n_arts].local_path, sizeof(arts[n_arts].local_path), "%s", dagger_path);
            snprintf(arts[n_arts].remote_name, sizeof(arts[n_arts].remote_name), "dagger.krdemo");
            n_arts++;
        }
    }

    remote_entry rem[MAX_REMOTE_SHAS];
    size_t n_rem = fetch_remote_shas(edge_host, edge_dir, rem, MAX_REMOTE_SHAS);

    size_t pushed = 0, skipped = 0;
    for (size_t i = 0; i < n_arts; ++i) {
        bool same = false;
        for (size_t j = 0; j < n_rem; ++j) {
            if (strcmp(rem[j].name, arts[i].remote_name) == 0 &&
                strcmp(rem[j].sha, arts[i].local_sha) == 0) {
                same = true;
                break;
            }
        }
        if (same) {
            skipped++;
            continue;
        }
        if (dry_run) {
            char msg[1024];
            snprintf(msg, sizeof(msg), "[dry-run] would push %s (%lld B, sha256=%.16s)",
                     arts[i].remote_name, arts[i].size_bytes, arts[i].local_sha);
            log_msg(msg);
            continue;
        }
        if (atomic_push_edge(edge_host, edge_dir, &arts[i])) {
            pushed++;
        }
    }

    char summary[256];
    snprintf(summary, sizeof(summary), "sync complete: checked=%zu updated=%zu unchanged=%zu",
             n_arts, pushed, skipped);
    log_msg(summary);
    return 0;
}
