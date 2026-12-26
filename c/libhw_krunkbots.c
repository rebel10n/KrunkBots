/*
 * libhw_krunkbots.c - Native holyWisp C11 App Module (hw_app_module_v1).
 *
 * Loaded directly inside holyWisp via:
 *   HOLYWISP_APP_DIR=/home/dev/src/krunkbots/c (or /usr/lib/holywisp/apps)
 *   use krunkbots /home/dev/src/krunkbots/ops/krunkbots-pool.conf;
 *
 * Eliminates any separate supervisor daemon process, separate listen port,
 * and reverse-proxy hop. Serves control endpoints directly inside holyWisp
 * on /krunkbots/{status,healthz,metrics} and /_hw/krunkbots/{status,healthz,metrics},
 * and exports hw_app_health_v1 for hw_libs_health.
 *
 * Build:
 *   cc -std=c11 -O3 -Wall -Wextra -Werror -fPIC -shared \
 *     -I/home/dev/src/holyWisp/include \
 *     -o c/libhw_krunkbots.so c/libhw_krunkbots.c -lpthread
 */

#define _GNU_SOURCE
#define _POSIX_C_SOURCE 200809L

#include <ctype.h>
#include <errno.h>
#include <fcntl.h>
#include <poll.h>
#include <pthread.h>
#include <signal.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <strings.h>
#include <sys/prctl.h>
#include <sys/stat.h>
#include <sys/types.h>
#include <sys/wait.h>
#include <time.h>
#include <unistd.h>

#include "holywisp/app.h"

#define MAX_SLOTS 128
#define MAX_REGIONS 16
#define MAX_LOBBIES 512
#define LINE_BUF_CAP 4096
#define RESP_BUF_CAP (512 * 1024)

typedef struct {
    char game_id[32];
    char region[32];
    int players;
    int max_players;
    int map_idx;
} LobbyEntry;

typedef enum {
    BOT_STOPPED = 0,
    BOT_STARTING = 1,
    BOT_RUNNING = 2,
    BOT_BACKOFF = 3
} BotState;

typedef struct {
    char id[48];
    char title[16];
    char egress_ip[64];
    char proxy_url[256];
    char ws_url[256];
    char http_base[256];
    char base_region[32];
    char cur_region[32];
    char pinned_game[64];
    char assigned_game[64];
    int public_mode;

    pid_t pid;
    int pipe_fd;
    BotState state;
    double start_mono;
    double next_start_mono;
    double backoff_s;
    int region_cursor;

    char game_id[64];
    int self_sid;
    int peer_count;
    int64_t span_ms;
    char end_reason[128];
    char shard_path[512];
    uint64_t shard_records;
    uint64_t shard_bytes;
    uint64_t s2c_frames;
    uint64_t c2s_frames;
    uint64_t decode_errors;
    uint64_t sessions;
    uint64_t rejoins;
    uint64_t restarts;
    uint64_t captcha_refreshes;
    int captcha_streak;
    uint64_t rss_kb;
    double ping_ms;
    double fps;
    int saw_captcha;
    char server_error[128];

    char line_buf[LINE_BUF_CAP];
    size_t line_len;
} BotSlot;

typedef enum {
    EGRESS_MODE_WARP = 0,
    EGRESS_MODE_DIRECT = 1
} EgressMode;

static const char *egress_mode_name(EgressMode mode) {
    return (mode == EGRESS_MODE_DIRECT) ? "direct" : "warp";
}

typedef struct {
    char config_path[512];
    char binary[512];
    char weights[512];
    char out_dir[512];
    char state_dir[512];
    char session_file[512];
    char session_egress_hint[32];
    EgressMode egress_mode;
    char extra_args[1024];
    double duration_s;
    double restart_backoff_s;
    double max_backoff_s;
    double stagger_s;
    int max_per_ip;
    int class_index;
    int rotate_regions;
    char regions[MAX_REGIONS][32];
    int region_count;
    BotSlot slots[MAX_SLOTS];
    int slot_count;
    LobbyEntry lobbies[MAX_LOBBIES];
    int lobby_count;
    double lobby_cache_mono;
    int lobby_proxy_cursor;

    pthread_mutex_t mu;
    pthread_t sup_thread;
    int thread_started;
    volatile int stop_flag;

    double start_mono;
    double last_rss_mono;
    uint64_t host_rss_kb;
    uint64_t tot_records;
    uint64_t tot_bytes;
    uint64_t tot_sessions;
} KrunkbotsMod;

static double now_mono(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

static void copy_str(char *dst, size_t cap, const char *src) {
    if (cap == 0) return;
    if (!src) {
        dst[0] = '\0';
        return;
    }
    size_t n = strlen(src);
    if (n >= cap) n = cap - 1;
    memcpy(dst, src, n);
    dst[n] = '\0';
}

static void trim_ws(char *s) {
    size_t len = strlen(s);
    while (len > 0 && (s[len - 1] == '\n' || s[len - 1] == '\r' ||
                       s[len - 1] == ' ' || s[len - 1] == '\t')) {
        s[--len] = '\0';
    }
    char *p = s;
    while (*p == ' ' || *p == '\t') p++;
    if (p != s) memmove(s, p, strlen(p) + 1);
}

static void ensure_dir(const char *path) {
    if (!path || !*path) return;
    char tmp[512];
    copy_str(tmp, sizeof(tmp), path);
    for (char *p = tmp + 1; *p; p++) {
        if (*p == '/') {
            *p = '\0';
            mkdir(tmp, 0755);
            *p = '/';
        }
    }
    mkdir(tmp, 0755);
}

static void sanitize_url(const char *in, char *out, size_t cap) {
    if (!in || !*in) {
        if (cap > 0) out[0] = '\0';
        return;
    }
    const char *scheme_end = strstr(in, "://");
    const char *host_start = scheme_end ? scheme_end + 3 : in;
    const char *slash = strchr(host_start, '/');
    const char *qmark = strchr(host_start, '?');
    const char *at = strchr(host_start, '@');
    if (at && (!slash || at < slash)) {
        size_t prefix_len = scheme_end ? (size_t)(scheme_end + 3 - in) : 0;
        const char *after_at = at + 1;
        size_t tail_len = qmark ? (size_t)(qmark - after_at) : strlen(after_at);
        if (prefix_len + tail_len >= cap) {
            tail_len = (cap > prefix_len + 1) ? (cap - prefix_len - 1) : 0;
        }
        if (prefix_len > 0) memcpy(out, in, prefix_len);
        if (tail_len > 0) memcpy(out + prefix_len, after_at, tail_len);
        out[prefix_len + tail_len] = '\0';
    } else {
        size_t len = qmark ? (size_t)(qmark - in) : strlen(in);
        if (len >= cap) len = cap - 1;
        memcpy(out, in, len);
        out[len] = '\0';
    }
}

static void json_escape(const char *in, char *out, size_t cap) {
    size_t o = 0;
    if (!in) in = "";
    for (const unsigned char *p = (const unsigned char *)in; *p && o + 2 < cap; p++) {
        if (*p == '"' || *p == '\\') {
            if (o + 2 >= cap) break;
            out[o++] = '\\';
            out[o++] = (char)*p;
        } else if (*p < 0x20 || *p >= 0x7f) {
            out[o++] = ' ';
        } else {
            out[o++] = (char)*p;
        }
    }
    if (cap > 0) out[o] = '\0';
}

static uint64_t read_proc_rss_kb(pid_t pid) {
    if (pid <= 0) return 0;
    char path[64];
    snprintf(path, sizeof(path), "/proc/%d/status", (int)pid);
    FILE *fp = fopen(path, "r");
    if (!fp) return 0;
    char line[256];
    uint64_t rss = 0;
    while (fgets(line, sizeof(line), fp)) {
        if (strncmp(line, "VmRSS:", 6) == 0) {
            unsigned long long kb = 0;
            if (sscanf(line + 6, "%llu", &kb) == 1) rss = (uint64_t)kb;
            break;
        }
    }
    fclose(fp);
    return rss;
}

static const char *state_name(BotState s) {
    switch (s) {
        case BOT_STOPPED:  return "stopped";
        case BOT_STARTING: return "starting";
        case BOT_RUNNING:  return "running";
        case BOT_BACKOFF:  return "backoff";
    }
    return "unknown";
}

static int read_session_egress_hint(const char *path, char *out, size_t cap) {
    if (cap > 0) out[0] = '\0';
    FILE *fp = fopen(path, "r");
    if (!fp) return -1;
    char line[1024];
    int found = 1;
    while (fgets(line, sizeof(line), fp)) {
        trim_ws(line);
        if (line[0] == '\0' || line[0] == '#') continue;
        const char *p = line;
        if (strncmp(p, "export ", 7) == 0) {
            p += 7;
            while (*p == ' ' || *p == '\t') p++;
        }
        if (strncmp(p, "EGRESS_HINT=", 12) != 0) continue;
        char val[64];
        copy_str(val, sizeof(val), p + 12);
        trim_ws(val);
        size_t len = strlen(val);
        if (len >= 2 && ((val[0] == '"' && val[len - 1] == '"') ||
                         (val[0] == '\'' && val[len - 1] == '\''))) {
            val[len - 1] = '\0';
            memmove(val, val + 1, len - 1);
            trim_ws(val);
        }
        for (size_t i = 0; val[i]; i++) {
            val[i] = (char)tolower((unsigned char)val[i]);
        }
        copy_str(out, cap, val);
        found = 0;
        break;
    }
    fclose(fp);
    return found;
}

static int parse_slot(KrunkbotsMod *m, const char *val) {
    if (m->slot_count >= MAX_SLOTS) return -1;
    char buf[1024];
    copy_str(buf, sizeof(buf), val);

    char *fields[8];
    int nf = 0;
    char *p = buf;
    while (nf < 8) {
        fields[nf++] = p;
        char *bar = strchr(p, '|');
        if (!bar) break;
        *bar = '\0';
        p = bar + 1;
    }
    if (nf < 7) return -1;

    BotSlot *s = &m->slots[m->slot_count];
    memset(s, 0, sizeof(*s));
    copy_str(s->id, sizeof(s->id), fields[0]);
    copy_str(s->title, sizeof(s->title), fields[1]);
    copy_str(s->egress_ip, sizeof(s->egress_ip), fields[2]);
    copy_str(s->proxy_url, sizeof(s->proxy_url), fields[3]);
    copy_str(s->ws_url, sizeof(s->ws_url), fields[4]);
    copy_str(s->http_base, sizeof(s->http_base), fields[5]);
    copy_str(s->base_region, sizeof(s->base_region), fields[6]);
    copy_str(s->cur_region, sizeof(s->cur_region), fields[6]);
    if (nf >= 8 && fields[7][0]) {
        copy_str(s->pinned_game, sizeof(s->pinned_game), fields[7]);
    }
    s->public_mode = (strcmp(s->title, "krunker") == 0 && s->http_base[0] != '\0') ? 1 : 0;
    s->pipe_fd = -1;
    s->self_sid = -1;
    s->ping_ms = -1.0;
    s->fps = 0.0;
    s->state = BOT_STOPPED;
    s->backoff_s = m->restart_backoff_s;
    s->region_cursor = m->slot_count;
    copy_str(s->end_reason, sizeof(s->end_reason), "none");

    m->slot_count++;
    return 0;
}

static int load_config(KrunkbotsMod *m, const char *path, char *err, size_t err_cap) {
    FILE *fp = fopen(path, "r");
    if (!fp) {
        if (err && err_cap) snprintf(err, err_cap, "cannot open %s: %s", path, strerror(errno));
        return -1;
    }
    copy_str(m->config_path, sizeof(m->config_path), path);
    copy_str(m->binary, sizeof(m->binary), "/home/dev/src/krunkbots/c/kn_krunker_policy");
    copy_str(m->weights, sizeof(m->weights), "/var/tmp/krunk-data/aim_training/champion.krbot");
    copy_str(m->out_dir, sizeof(m->out_dir), "/var/tmp/krunk-data/sleeper/prod_pool");
    copy_str(m->state_dir, sizeof(m->state_dir), "/var/tmp/krunk-data/bot_service");
    m->session_file[0] = '\0';
    m->session_egress_hint[0] = '\0';
    m->egress_mode = EGRESS_MODE_WARP;
    m->extra_args[0] = '\0';
    m->duration_s = 60.0;
    m->restart_backoff_s = 2.0;
    m->max_backoff_s = 30.0;
    m->stagger_s = 0.40;
    m->max_per_ip = 3;
    m->class_index = 1;
    m->rotate_regions = 1;
    copy_str(m->regions[0], sizeof(m->regions[0]), "us-nj");
    copy_str(m->regions[1], sizeof(m->regions[1]), "us-ca-sv");
    copy_str(m->regions[2], sizeof(m->regions[2]), "us-tx");
    copy_str(m->regions[3], sizeof(m->regions[3]), "eu-fra");
    m->region_count = 4;
    m->slot_count = 0;

    char line[1024];
    int lineno = 0;
    while (fgets(line, sizeof(line), fp)) {
        lineno++;
        trim_ws(line);
        if (line[0] == '\0' || line[0] == '#') continue;
        char *eq = strchr(line, '=');
        if (!eq) {
            if (err && err_cap) snprintf(err, err_cap, "%s:%d expected key = value", path, lineno);
            fclose(fp);
            return -1;
        }
        *eq = '\0';
        char *k = line;
        char *v = eq + 1;
        trim_ws(k);
        trim_ws(v);

        if (strcmp(k, "binary") == 0) {
            copy_str(m->binary, sizeof(m->binary), v);
        } else if (strcmp(k, "weights") == 0) {
            copy_str(m->weights, sizeof(m->weights), v);
        } else if (strcmp(k, "out_dir") == 0) {
            copy_str(m->out_dir, sizeof(m->out_dir), v);
        } else if (strcmp(k, "state_dir") == 0) {
            copy_str(m->state_dir, sizeof(m->state_dir), v);
        } else if (strcmp(k, "session_file") == 0) {
            copy_str(m->session_file, sizeof(m->session_file), v);
        } else if (strcmp(k, "egress_mode") == 0) {
            if (strcasecmp(v, "warp") == 0) {
                m->egress_mode = EGRESS_MODE_WARP;
            } else if (strcasecmp(v, "direct") == 0) {
                m->egress_mode = EGRESS_MODE_DIRECT;
            } else {
                if (err && err_cap) {
                    snprintf(err, err_cap, "%s:%d invalid egress_mode '%s' (expected warp or direct)",
                             path, lineno, v);
                }
                fclose(fp);
                return -1;
            }
        } else if (strcmp(k, "extra_args") == 0) {
            copy_str(m->extra_args, sizeof(m->extra_args), v);
        } else if (strcmp(k, "control_host") == 0 || strcmp(k, "control_port") == 0) {
            /* Ignored in-process: holyWisp owns the listener. */
        } else if (strcmp(k, "duration_s") == 0) {
            m->duration_s = atof(v);
        } else if (strcmp(k, "restart_backoff_s") == 0) {
            m->restart_backoff_s = atof(v);
        } else if (strcmp(k, "max_backoff_s") == 0) {
            m->max_backoff_s = atof(v);
        } else if (strcmp(k, "stagger_s") == 0) {
            m->stagger_s = atof(v);
        } else if (strcmp(k, "max_per_ip") == 0) {
            m->max_per_ip = atoi(v);
            if (m->max_per_ip < 1) m->max_per_ip = 1;
        } else if (strcmp(k, "class_index") == 0) {
            m->class_index = atoi(v);
        } else if (strcmp(k, "rotate_regions") == 0) {
            m->rotate_regions = (strcmp(v, "1") == 0 || strcmp(v, "true") == 0 || strcmp(v, "on") == 0);
        } else if (strcmp(k, "regions") == 0) {
            m->region_count = 0;
            char rbuf[512];
            copy_str(rbuf, sizeof(rbuf), v);
            char *rp = rbuf;
            while (*rp && m->region_count < MAX_REGIONS) {
                char *comma = strchr(rp, ',');
                if (comma) *comma = '\0';
                trim_ws(rp);
                if (*rp) copy_str(m->regions[m->region_count++], sizeof(m->regions[0]), rp);
                if (!comma) break;
                rp = comma + 1;
            }
        } else if (strcmp(k, "slot") == 0) {
            if (parse_slot(m, v) != 0) {
                if (err && err_cap) snprintf(err, err_cap, "%s:%d invalid slot", path, lineno);
                fclose(fp);
                return -1;
            }
        } else {
            if (err && err_cap) snprintf(err, err_cap, "%s:%d unknown key '%s'", path, lineno, k);
            fclose(fp);
            return -1;
        }
    }
    fclose(fp);

    if (m->slot_count <= 0) {
        if (err && err_cap) snprintf(err, err_cap, "%s: no slots configured", path);
        return -1;
    }
    if (access(m->binary, X_OK) != 0) {
        if (err && err_cap) snprintf(err, err_cap, "bot binary not executable: %s", m->binary);
        return -1;
    }
    if (m->session_file[0]) {
        if (access(m->session_file, R_OK) != 0) {
            if (err && err_cap) {
                snprintf(err, err_cap, "session_file not readable: %s", m->session_file);
            }
            return -1;
        }
        int hint_rc = read_session_egress_hint(
            m->session_file, m->session_egress_hint, sizeof(m->session_egress_hint));
        if (hint_rc < 0) {
            if (err && err_cap) {
                snprintf(err, err_cap, "session_file unreadable: %s", m->session_file);
            }
            return -1;
        }
        const char *mode_str = egress_mode_name(m->egress_mode);
        if (hint_rc == 0 && m->session_egress_hint[0]) {
            int hint_matches = 0;
            if (m->egress_mode == EGRESS_MODE_DIRECT &&
                strcmp(m->session_egress_hint, "direct") == 0) {
                hint_matches = 1;
            } else if (m->egress_mode == EGRESS_MODE_WARP &&
                       (strcmp(m->session_egress_hint, "warp") == 0 ||
                        strcmp(m->session_egress_hint, "proxy") == 0)) {
                hint_matches = 1;
            }
            if (!hint_matches) {
                fprintf(stderr,
                        "[krunkbots] ERROR: session_file=%s has EGRESS_HINT=%s which differs from "
                        "egress_mode=%s; the session cookie is bound to the egress that minted it "
                        "and will not validate from a different one\n",
                        m->session_file, m->session_egress_hint, mode_str);
                if (err && err_cap) {
                    snprintf(err, err_cap,
                             "refusing session_file=%s: EGRESS_HINT=%s mismatches egress_mode=%s "
                             "(session cookie is bound to the egress that minted it)",
                             m->session_file, m->session_egress_hint, mode_str);
                }
                return -1;
            }
        } else {
            fprintf(stderr,
                    "[krunkbots] WARN: session_file=%s has no EGRESS_HINT; ensure it was minted "
                    "on the same egress as egress_mode=%s\n",
                    m->session_file, mode_str);
        }
        fprintf(stderr, "[krunkbots] session_file=%s egress_mode=%s egress_hint=%s\n",
                m->session_file, mode_str,
                m->session_egress_hint[0] ? m->session_egress_hint : "unset");
    }
    fprintf(stderr, "[krunkbots] resolved egress_mode=%s\n", egress_mode_name(m->egress_mode));
    if (m->extra_args[0]) {
        fprintf(stderr, "[krunkbots] extra_args=%s\n", m->extra_args);
    }
    for (int i = 0; i < m->slot_count; i++) {
        int same_ip = 1;
        for (int j = i + 1; j < m->slot_count; j++) {
            if (strcmp(m->slots[i].id, m->slots[j].id) == 0) {
                if (err && err_cap) snprintf(err, err_cap, "duplicate slot id '%s'", m->slots[i].id);
                return -1;
            }
            if (m->slots[i].egress_ip[0] &&
                strcmp(m->slots[i].egress_ip, m->slots[j].egress_ip) == 0 &&
                strcmp(m->slots[i].title, m->slots[j].title) == 0) {
                same_ip++;
                if (same_ip > m->max_per_ip) {
                    if (err && err_cap) {
                        snprintf(err, err_cap, "egress_ip '%s' exceeds max_per_ip=%d for title '%s'",
                                 m->slots[i].egress_ip, m->max_per_ip, m->slots[i].title);
                    }
                    return -1;
                }
            }
            if (m->slots[i].pinned_game[0] &&
                strcmp(m->slots[i].pinned_game, m->slots[j].pinned_game) == 0) {
                if (err && err_cap) {
                    snprintf(err, err_cap, "duplicate pinned_game '%s'", m->slots[i].pinned_game);
                }
                return -1;
            }
        }
    }
    return 0;
}

static int json_find_str(const char *buf, const char *key, char *out, size_t cap) {
    char pat[64];
    snprintf(pat, sizeof(pat), "\"%s\":", key);
    const char *p = strstr(buf, pat);
    if (!p) return -1;
    p += strlen(pat);
    while (*p == ' ' || *p == '\t') p++;
    if (*p != '"') return -1;
    p++;
    const char *e = strchr(p, '"');
    if (!e) return -1;
    size_t n = (size_t)(e - p);
    if (n >= cap) n = cap - 1;
    memcpy(out, p, n);
    out[n] = '\0';
    return 0;
}

static int json_find_i64(const char *buf, const char *key, int64_t *out) {
    char pat[64];
    snprintf(pat, sizeof(pat), "\"%s\":", key);
    const char *p = strstr(buf, pat);
    if (!p) return -1;
    p += strlen(pat);
    while (*p == ' ' || *p == '\t') p++;
    char *end = NULL;
    long long v = strtoll(p, &end, 10);
    if (end == p) return -1;
    *out = (int64_t)v;
    return 0;
}

static int json_find_f64(const char *buf, const char *key, double *out) {
    char pat[64];
    snprintf(pat, sizeof(pat), "\"%s\":", key);
    const char *p = strstr(buf, pat);
    if (!p) return -1;
    p += strlen(pat);
    while (*p == ' ' || *p == '\t') p++;
    char *end = NULL;
    double v = strtod(p, &end);
    if (end == p) return -1;
    *out = v;
    return 0;
}

static void read_slot_summary(const KrunkbotsMod *m, BotSlot *s) {
    char path[600];
    snprintf(path, sizeof(path), "%s/summary_%s.json", m->state_dir, s->id);
    FILE *fp = fopen(path, "r");
    if (!fp) return;
    char buf[8192];
    size_t n = fread(buf, 1, sizeof(buf) - 1, fp);
    buf[n] = '\0';
    fclose(fp);

    char tmp[512];
    int64_t v = 0;
    if (json_find_str(buf, "game_id", tmp, sizeof(tmp)) == 0 && tmp[0]) {
        copy_str(s->game_id, sizeof(s->game_id), tmp);
    }
    if (json_find_str(buf, "shard_path", tmp, sizeof(tmp)) == 0 && tmp[0]) {
        copy_str(s->shard_path, sizeof(s->shard_path), tmp);
    }
    if (json_find_i64(buf, "self_sid", &v) == 0) s->self_sid = (int)v;
    if (json_find_i64(buf, "peer_count", &v) == 0) s->peer_count = (int)v;
    if (json_find_i64(buf, "shard_records", &v) == 0 && v >= 0) s->shard_records = (uint64_t)v;
    if (json_find_i64(buf, "shard_bytes", &v) == 0 && v >= 0) s->shard_bytes = (uint64_t)v;
    if (json_find_i64(buf, "s2c_frames", &v) == 0 && v >= 0) s->s2c_frames = (uint64_t)v;
    if (json_find_i64(buf, "c2s_frames", &v) == 0 && v >= 0) s->c2s_frames = (uint64_t)v;
    if (json_find_i64(buf, "decode_errors", &v) == 0 && v >= 0) s->decode_errors = (uint64_t)v;
    double dv = 0.0;
    if (json_find_f64(buf, "ping_ms", &dv) == 0) s->ping_ms = dv;
    if (json_find_f64(buf, "fps", &dv) == 0 && dv >= 0.0) s->fps = dv;
    int64_t t0 = 0, t1 = 0;
    if (json_find_i64(buf, "first_t_ms", &t0) == 0 &&
        json_find_i64(buf, "last_t_ms", &t1) == 0 && t1 > t0) {
        s->span_ms = t1 - t0;
    }
}

static double backoff_with_jitter(double base_s, double cap_s) {
    static uint32_t s_rng = 0;
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    uint32_t x = s_rng ^ (uint32_t)ts.tv_nsec ^ (uint32_t)(ts.tv_sec * 2654435761u);
    x ^= x << 13;
    x ^= x >> 17;
    x ^= x << 5;
    s_rng = x ? x : 0x9e3779b9u;
    /* +/-15% jitter, clamped to [1.0, cap_s]. */
    double frac = (double)(s_rng % 3001u) / 10000.0; /* 0.0000 .. 0.3000 */
    double val = base_s * (0.85 + frac);
    if (val > cap_s) val = cap_s;
    if (val < 1.0) val = 1.0;
    return val;
}

static void parse_bot_line(BotSlot *s, const char *line) {
    const char *p = NULL;
    if ((p = strstr(line, "seek-game HTTP 200 gameId=")) != NULL) {
        p += strlen("seek-game HTTP 200 gameId=");
        size_t i = 0;
        while (p[i] && !isspace((unsigned char)p[i]) && i + 1 < sizeof(s->game_id)) {
            s->game_id[i] = p[i];
            i++;
        }
        s->game_id[i] = '\0';
        if (s->game_id[0]) s->assigned_game[0] = '\0';
        s->state = BOT_RUNNING;
    } else if ((p = strstr(line, "game_id=")) != NULL) {
        p += strlen("game_id=");
        size_t i = 0;
        while (p[i] && !isspace((unsigned char)p[i]) && i + 1 < sizeof(s->game_id)) {
            s->game_id[i] = p[i];
            i++;
        }
        s->game_id[i] = '\0';
        if (s->game_id[0]) s->assigned_game[0] = '\0';
    } else if ((p = strstr(line, "self player sid=")) != NULL) {
        s->self_sid = atoi(p + strlen("self player sid="));
        s->state = BOT_RUNNING;
    } else if (strstr(line, "WS handshake ok") != NULL || strstr(line, "match start") != NULL) {
        s->state = BOT_RUNNING;
    } else if (strstr(line, "CaptchaRequired") != NULL) {
        s->saw_captcha = 1;
        s->captcha_refreshes++;
        copy_str(s->server_error, sizeof(s->server_error), "CaptchaRequired");
    } else if ((p = strstr(line, "server_error=")) != NULL) {
        p += strlen("server_error=");
        if (*p) copy_str(s->server_error, sizeof(s->server_error), p);
    } else if ((p = strstr(line, "shard_path=")) != NULL) {
        copy_str(s->shard_path, sizeof(s->shard_path), p + strlen("shard_path="));
    } else if ((p = strstr(line, "shard_bytes=")) != NULL) {
        s->shard_bytes = strtoull(p + strlen("shard_bytes="), NULL, 10);
    } else if ((p = strstr(line, "shard_records=")) != NULL) {
        s->shard_records = strtoull(p + strlen("shard_records="), NULL, 10);
    } else if ((p = strstr(line, "span_ms=")) != NULL) {
        s->span_ms = strtoll(p + strlen("span_ms="), NULL, 10);
    }
    if ((p = strstr(line, "ping_ms=")) != NULL) {
        s->ping_ms = strtod(p + strlen("ping_ms="), NULL);
    }
    if ((p = strstr(line, "fps=")) != NULL) {
        double fv = strtod(p + strlen("fps="), NULL);
        if (fv >= 0.0) s->fps = fv;
    }
}

static void drain_bot_pipe(BotSlot *s) {
    if (s->pipe_fd < 0) return;
    char buf[1024];
    for (;;) {
        ssize_t n = read(s->pipe_fd, buf, sizeof(buf));
        if (n > 0) {
            const char *p = buf;
            size_t rem = (size_t)n;
            while (rem > 0) {
                const char *nl = (const char *)memchr(p, '\n', rem);
                const char *cr = (const char *)memchr(p, '\r', nl ? (size_t)(nl - p) : rem);
                const char *sep = cr ? cr : nl;
                size_t chunk = sep ? (size_t)(sep - p) : rem;
                while (chunk > 0) {
                    size_t space = sizeof(s->line_buf) - 1 - s->line_len;
                    size_t take = (chunk < space) ? chunk : space;
                    if (take > 0) {
                        memcpy(s->line_buf + s->line_len, p, take);
                        s->line_len += take;
                        p += take;
                        chunk -= take;
                        rem -= take;
                    }
                    if (s->line_len + 1 >= sizeof(s->line_buf)) {
                        s->line_buf[s->line_len] = '\0';
                        parse_bot_line(s, s->line_buf);
                        s->line_len = 0;
                    }
                }
                if (sep) {
                    if (s->line_len > 0) {
                        s->line_buf[s->line_len] = '\0';
                        parse_bot_line(s, s->line_buf);
                        s->line_len = 0;
                    }
                    p++;
                    rem--;
                }
            }
        } else if (n == 0) {
            close(s->pipe_fd);
            s->pipe_fd = -1;
            break;
        } else {
            if (errno == EAGAIN || errno == EWOULDBLOCK) break;
            close(s->pipe_fd);
            s->pipe_fd = -1;
            break;
        }
    }
}

static int cmp_lobby_desc(const void *a, const void *b) {
    const LobbyEntry *la = (const LobbyEntry *)a;
    const LobbyEntry *lb = (const LobbyEntry *)b;
    /* Prefer populated lobbies (players >= 2) with open seats, highest players first. */
    int pa = (la->players >= 2) ? (100 + la->players) : la->players;
    int pb = (lb->players >= 2) ? (100 + lb->players) : lb->players;
    if (pb != pa) return pb - pa;
    return strcmp(la->game_id, lb->game_id);
}

static int parse_meta_int(const char *meta, const char *end, const char *key, int *out) {
    char pat[32];
    snprintf(pat, sizeof(pat), "\"%s\":", key);
    size_t plen = strlen(pat);
    const char *p = meta;
    while (p < end) {
        const char *hit = strstr(p, pat);
        if (!hit || hit >= end) return -1;
        const char *v = hit + plen;
        while (v < end && (*v == ' ' || *v == '\t')) v++;
        char *ep = NULL;
        long val = strtol(v, &ep, 10);
        if (ep != v) {
            *out = (int)val;
            return 0;
        }
        p = hit + 1;
    }
    return -1;
}

static int parse_lobby_buffer(const char *buf, const char regions[MAX_REGIONS][32], int region_count,
                              LobbyEntry *out_lobbies, int max_lobbies) {
    const char *p = strstr(buf, "\"games\":[");
    if (!p) return 0;
    p += strlen("\"games\":[");

    int count = 0;
    while (*p && count < max_lobbies) {
        while (*p && *p != '[' && *p != ']') p++;
        if (*p != '[') break;
        p++; /* inside ["ID","reg",players,max,{meta},...] */
        if (*p != '"') { while (*p && *p != ']') p++; if (*p == ']') p++; continue; }
        p++;
        const char *id_start = p;
        while (*p && *p != '"') p++;
        if (*p != '"') break;
        size_t id_len = (size_t)(p - id_start);
        p++;
        if (*p == ',') p++;
        if (*p != '"') { while (*p && *p != ']') p++; if (*p == ']') p++; continue; }
        p++;
        const char *reg_start = p;
        while (*p && *p != '"') p++;
        if (*p != '"') break;
        size_t reg_len = (size_t)(p - reg_start);
        p++;
        if (*p == ',') p++;
        char *ep = NULL;
        int players = (int)strtol(p, &ep, 10);
        if (ep == p) { while (*p && *p != ']') p++; if (*p == ']') p++; continue; }
        p = ep;
        if (*p == ',') p++;
        int max_p = (int)strtol(p, &ep, 10);
        if (ep == p) { while (*p && *p != ']') p++; if (*p == ']') p++; continue; }
        p = ep;
        const char *meta_start = strchr(p, '{');
        if (!meta_start) break;
        const char *meta_end = strchr(meta_start, '}');
        if (!meta_end) break;
        p = meta_end + 1;
        while (*p && *p != ']') p++;
        if (*p == ']') p++;

        int is_custom = 1, custom_map = 0, map_idx = -1, has_pw = 0, is_oc = 0;
        if (parse_meta_int(meta_start, meta_end, "c", &is_custom) != 0) continue;
        (void)parse_meta_int(meta_start, meta_end, "cm", &custom_map);
        if (parse_meta_int(meta_start, meta_end, "m", &map_idx) != 0) continue;
        (void)parse_meta_int(meta_start, meta_end, "pw", &has_pw);
        (void)parse_meta_int(meta_start, meta_end, "oc", &is_oc);

        /* Strictly official public non-custom lobbies with open seat and official map 0..46. */
        if (is_custom != 0 || custom_map != 0 || has_pw != 0 || is_oc != 0) continue;
        if (map_idx < 0 || map_idx > 46) continue;
        if (max_p <= 0 || max_p > 16 || players >= max_p) continue;
        if (id_len == 0 || id_len >= sizeof(out_lobbies[0].game_id)) continue;
        if (reg_len == 0 || reg_len >= sizeof(out_lobbies[0].region)) continue;
        if (region_count > 0) {
            int allowed = 0;
            for (int ri = 0; ri < region_count; ri++) {
                if (strlen(regions[ri]) == reg_len &&
                    memcmp(regions[ri], reg_start, reg_len) == 0) {
                    allowed = 1;
                    break;
                }
            }
            if (!allowed) continue;
        }

        LobbyEntry *e = &out_lobbies[count++];
        memcpy(e->game_id, id_start, id_len);
        e->game_id[id_len] = '\0';
        memcpy(e->region, reg_start, reg_len);
        e->region[reg_len] = '\0';
        e->players = players;
        e->max_players = max_p;
        e->map_idx = map_idx;
    }
    return count;
}

/* Called WITHOUT m->mu held: checks TTL, fetches with proxy failover, updates cache under lock. */
static void refresh_lobby_cache(KrunkbotsMod *m, double now) {
    char proxies[4][256];
    int n_proxies = 0;
    char regions[MAX_REGIONS][32];
    int region_count = 0;

    pthread_mutex_lock(&m->mu);
    if (m->lobby_count > 0 && (now - m->lobby_cache_mono) < 30.0) {
        pthread_mutex_unlock(&m->mu);
        return;
    }
    if (m->lobby_count == 0 && m->lobby_cache_mono > 0.0 && (now - m->lobby_cache_mono) < 5.0) {
        pthread_mutex_unlock(&m->mu);
        return;
    }
    for (int tries = 0; tries < m->slot_count && n_proxies < 4; tries++) {
        int idx = (m->lobby_proxy_cursor + tries) % m->slot_count;
        if (!m->slots[idx].proxy_url[0]) continue;
        int dup = 0;
        for (int j = 0; j < n_proxies; j++) {
            if (strcmp(proxies[j], m->slots[idx].proxy_url) == 0) {
                dup = 1;
                break;
            }
        }
        if (!dup) {
            copy_str(proxies[n_proxies++], sizeof(proxies[0]), m->slots[idx].proxy_url);
        }
    }
    if (m->slot_count > 0) {
        m->lobby_proxy_cursor = (m->lobby_proxy_cursor + 1) % m->slot_count;
    }
    region_count = m->region_count;
    memcpy(regions, m->regions, sizeof(regions));
    pthread_mutex_unlock(&m->mu);

    LobbyEntry *tmp_lobbies = (LobbyEntry *)calloc(MAX_LOBBIES, sizeof(LobbyEntry));
    if (!tmp_lobbies) return;
    int count = 0;
    int attempts = (n_proxies > 0) ? n_proxies : 1;

    for (int a = 0; a < attempts; a++) {
        char cmd[512];
        if (n_proxies > 0) {
            const char *hostport = strstr(proxies[a], "://");
            hostport = hostport ? hostport + 3 : proxies[a];
            snprintf(cmd, sizeof(cmd),
                     "curl -sS --max-time 6 --socks5-hostname '%.255s' "
                     "'https://matchmaker.krunker.io/game-list?hostname=krunker.io' 2>/dev/null",
                     hostport);
        } else {
            snprintf(cmd, sizeof(cmd),
                     "curl -sS --max-time 6 "
                     "'https://matchmaker.krunker.io/game-list?hostname=krunker.io' 2>/dev/null");
        }

        FILE *fp = popen(cmd, "r");
        if (!fp) continue;
        size_t cap = 512 * 1024;
        char *buf = (char *)malloc(cap);
        if (!buf) {
            pclose(fp);
            continue;
        }
        size_t len = 0;
        for (;;) {
            if (len + 4096 >= cap) {
                size_t ncap = cap * 2;
                if (ncap > 4 * 1024 * 1024) break;
                char *nb = (char *)realloc(buf, ncap);
                if (!nb) break;
                buf = nb;
                cap = ncap;
            }
            size_t n = fread(buf + len, 1, cap - len - 1, fp);
            if (n == 0) break;
            len += n;
        }
        buf[len] = '\0';
        pclose(fp);

        count = parse_lobby_buffer(buf, regions, region_count, tmp_lobbies, MAX_LOBBIES);
        free(buf);
        if (count > 0) break;
    }

    if (count > 0) {
        qsort(tmp_lobbies, (size_t)count, sizeof(LobbyEntry), cmp_lobby_desc);
    }

    double done_now = now_mono();
    pthread_mutex_lock(&m->mu);
    if (count > 0) {
        memcpy(m->lobbies, tmp_lobbies, (size_t)count * sizeof(LobbyEntry));
        m->lobby_count = count;
    } else {
        /* 5s negative cache on failure or empty list so we do not hammer matchmaker. */
        m->lobby_count = 0;
    }
    m->lobby_cache_mono = done_now;
    pthread_mutex_unlock(&m->mu);
    free(tmp_lobbies);
}

static int lobby_in_use(const KrunkbotsMod *m, const BotSlot *self, const char *gid) {
    for (int i = 0; i < m->slot_count; i++) {
        const BotSlot *o = &m->slots[i];
        if (o == self) continue;
        if (o->assigned_game[0] && strcmp(o->assigned_game, gid) == 0) return 1;
        if (o->pid > 0 && o->game_id[0] && strcmp(o->game_id, gid) == 0) return 1;
    }
    return 0;
}

static void assign_unique_lobby(KrunkbotsMod *m, BotSlot *s) {
    if (!s->public_mode || s->pinned_game[0]) return;
    s->assigned_game[0] = '\0';
    if (m->lobby_count <= 0) return;

    /* Pass 1: populated (>=2) in preferred region; Pass 2: populated (>=2) any region;
     * Pass 3: any non-empty (>=1) any region; Pass 4: any open official lobby. */
    for (int pass = 0; pass < 4; pass++) {
        for (int i = 0; i < m->lobby_count; i++) {
            const LobbyEntry *l = &m->lobbies[i];
            if (pass == 0 && (l->players < 2 || strcmp(l->region, s->cur_region) != 0)) continue;
            if (pass == 1 && l->players < 2) continue;
            if (pass == 2 && l->players < 1) continue;
            if (lobby_in_use(m, s, l->game_id)) continue;
            copy_str(s->assigned_game, sizeof(s->assigned_game), l->game_id);
            copy_str(s->cur_region, sizeof(s->cur_region), l->region);
            return;
        }
    }
}

static int spawn_slot(const KrunkbotsMod *m, BotSlot *s, double now) {
    if (s->pid > 0) return 0;
    int pfd[2];
    if (pipe2(pfd, O_CLOEXEC) != 0) return -1;

    char summary_path[600];
    char dur_buf[32];
    char class_buf[16];
    char name_buf[64];
    snprintf(summary_path, sizeof(summary_path), "%s/summary_%s.json", m->state_dir, s->id);
    snprintf(dur_buf, sizeof(dur_buf), "%.0f", m->duration_s);
    snprintf(class_buf, sizeof(class_buf), "%d", m->class_index);
    snprintf(name_buf, sizeof(name_buf), "kn_%s", s->id);

    /* Clear stale summary and per-session counters before fork so failed runs never carry over. */
    unlink(summary_path);
    s->game_id[0] = '\0';
    s->self_sid = -1;
    s->peer_count = 0;
    s->span_ms = 0;
    s->shard_path[0] = '\0';
    s->shard_records = 0;
    s->shard_bytes = 0;
    s->s2c_frames = 0;
    s->c2s_frames = 0;
    s->decode_errors = 0;
    s->ping_ms = -1.0;
    s->fps = 0.0;
    s->saw_captcha = 0;
    s->server_error[0] = '\0';
    s->line_len = 0;

    pid_t parent_pid = getpid();
    pid_t pid = fork();
    if (pid < 0) {
        close(pfd[0]);
        close(pfd[1]);
        return -1;
    }
    if (pid == 0) {
        /* Unblock inherited holyWisp signal mask and die immediately if parent exits. */
        sigset_t empty_mask;
        sigemptyset(&empty_mask);
        sigprocmask(SIG_SETMASK, &empty_mask, NULL);
        signal(SIGTERM, SIG_DFL);
        signal(SIGINT, SIG_DFL);
        signal(SIGPIPE, SIG_DFL);
        prctl(PR_SET_PDEATHSIG, SIGTERM);
        if (getppid() != parent_pid) _exit(0);

        close(pfd[0]);
        dup2(pfd[1], STDOUT_FILENO);
        dup2(pfd[1], STDERR_FILENO);
        close(pfd[1]);

        if (m->weights[0]) setenv("KN_POLICY_WEIGHTS", m->weights, 1);
        if (!getenv("KN_MAP_DIR") &&
            access("/opt/krunknative-svc/current/assets/maps/official", R_OK) == 0) {
            setenv("KN_MAP_DIR", "/opt/krunknative-svc/current/assets/maps/official", 0);
        }

        const char *argv[96];
        char extra_buf[1024];
        int ac = 0;
        argv[ac++] = m->binary;
        argv[ac++] = "--url";
        argv[ac++] = s->ws_url;
        argv[ac++] = "--title";
        argv[ac++] = s->title;
        argv[ac++] = "--out-dir";
        argv[ac++] = m->out_dir;
        argv[ac++] = "--summary-out";
        argv[ac++] = summary_path;
        argv[ac++] = "--name";
        argv[ac++] = name_buf;
        argv[ac++] = "--class";
        argv[ac++] = class_buf;
        argv[ac++] = "--duration";
        argv[ac++] = dur_buf;
        if (s->cur_region[0]) {
            argv[ac++] = "--region";
            argv[ac++] = s->cur_region;
        }
        if (s->http_base[0]) {
            argv[ac++] = "--http-base";
            argv[ac++] = s->http_base;
        }
        int use_proxy = (m->egress_mode == EGRESS_MODE_WARP && s->proxy_url[0] != '\0');
        if (s->public_mode) argv[ac++] = "--public";
        if (ac + 2 < 95) {
            argv[ac++] = "--egress-mode";
            argv[ac++] = egress_mode_name(m->egress_mode);
        }
        if (use_proxy) {
            argv[ac++] = "--proxy";
            argv[ac++] = s->proxy_url;
            argv[ac++] = "--use-proxy";
        }
        if (s->pinned_game[0]) {
            argv[ac++] = "--game-id";
            argv[ac++] = s->pinned_game;
        } else if (s->assigned_game[0]) {
            argv[ac++] = "--game";
            argv[ac++] = s->assigned_game;
        }
        if (m->session_file[0] && ac + 2 < 95) {
            argv[ac++] = "--session-file";
            argv[ac++] = m->session_file;
        }
        if (m->extra_args[0]) {
            copy_str(extra_buf, sizeof(extra_buf), m->extra_args);
            char *ep = extra_buf;
            while (*ep && ac + 1 < 95) {
                while (*ep == ' ' || *ep == '\t') ep++;
                if (!*ep) break;
                argv[ac++] = ep;
                while (*ep && *ep != ' ' && *ep != '\t') ep++;
                if (*ep) *ep++ = '\0';
            }
        }
        argv[ac] = NULL;

        execv(m->binary, (char *const *)argv);
        _exit(127);
    }

    close(pfd[1]);
    int flags = fcntl(pfd[0], F_GETFL, 0);
    if (flags >= 0) fcntl(pfd[0], F_SETFL, flags | O_NONBLOCK);

    s->pid = pid;
    s->pipe_fd = pfd[0];
    fprintf(stderr, "[krunkbots] spawn slot=%s egress_mode=%s use_proxy=%d\n",
            s->id, egress_mode_name(m->egress_mode),
            (m->egress_mode == EGRESS_MODE_WARP && s->proxy_url[0] != '\0') ? 1 : 0);
    s->state = BOT_STARTING;
    s->start_mono = now;
    s->self_sid = -1;
    s->peer_count = 0;
    s->saw_captcha = 0;
    s->server_error[0] = '\0';
    s->line_len = 0;
    s->sessions++;
    return 0;
}

static void rotate_slot_region(const KrunkbotsMod *m, BotSlot *s) {
    if (!m->rotate_regions || m->region_count <= 1 || s->pinned_game[0]) return;
    s->region_cursor = (s->region_cursor + 1) % m->region_count;
    copy_str(s->cur_region, sizeof(s->cur_region), m->regions[s->region_cursor]);
}

static void reap_slot(KrunkbotsMod *m, BotSlot *s, int status, double now) {
    drain_bot_pipe(s);
    if (s->pipe_fd >= 0) {
        close(s->pipe_fd);
        s->pipe_fd = -1;
    }
    read_slot_summary(m, s);
    m->tot_records += s->shard_records;
    m->tot_bytes += s->shard_bytes;
    m->tot_sessions++;

    s->pid = 0;
    s->rss_kb = 0;
    s->assigned_game[0] = '\0';
    double ran_s = now - s->start_mono;
    if (s->span_ms == 0 && ran_s > 0.0) s->span_ms = (int64_t)(ran_s * 1000.0);

    if (WIFEXITED(status)) {
        int code = WEXITSTATUS(status);
        if (s->saw_captcha) {
            copy_str(s->end_reason, sizeof(s->end_reason), "captcha_token_refresh");
            s->captcha_streak++;
            double cap_base = 15.0;
            for (int ci = 1; ci < s->captcha_streak && cap_base < 300.0; ci++) {
                cap_base *= 2.0;
            }
            if (cap_base > 300.0) cap_base = 300.0;
            s->backoff_s = backoff_with_jitter(cap_base, 300.0);
        } else if (code == 0) {
            if (s->pinned_game[0]) {
                copy_str(s->end_reason, sizeof(s->end_reason), "sticky_rejoin");
                s->rejoins++;
            } else {
                copy_str(s->end_reason, sizeof(s->end_reason), "completed");
                rotate_slot_region(m, s);
            }
            if (ran_s < 10.0) {
                /* Fast code == 0 exit: back off exponentially with jitter up to 300s. */
                double next_b = (s->backoff_s < m->restart_backoff_s)
                                    ? m->restart_backoff_s
                                    : s->backoff_s;
                next_b *= 2.0;
                if (next_b > 300.0) next_b = 300.0;
                s->backoff_s = backoff_with_jitter(next_b, 300.0);
            } else {
                s->captcha_streak = 0;
                s->backoff_s = m->restart_backoff_s;
            }
        } else if (s->server_error[0]) {
            char ec[128];
            copy_str(ec, sizeof(ec), s->server_error);
            snprintf(s->end_reason, sizeof(s->end_reason), "server_error:%.100s", ec);
            if (s->pinned_game[0]) {
                s->rejoins++;
                s->backoff_s = m->restart_backoff_s;
            } else {
                s->restarts++;
                rotate_slot_region(m, s);
                s->backoff_s = (s->backoff_s * 1.5 > m->max_backoff_s)
                                   ? m->max_backoff_s
                                   : s->backoff_s * 1.5;
            }
        } else {
            snprintf(s->end_reason, sizeof(s->end_reason), "exit_%d", code);
            s->restarts++;
            s->backoff_s = (s->backoff_s * 2.0 > m->max_backoff_s)
                               ? m->max_backoff_s
                               : s->backoff_s * 2.0;
        }
    } else if (WIFSIGNALED(status)) {
        snprintf(s->end_reason, sizeof(s->end_reason), "signal_%d", WTERMSIG(status));
        s->restarts++;
        s->backoff_s = (s->backoff_s * 2.0 > m->max_backoff_s)
                           ? m->max_backoff_s
                           : s->backoff_s * 2.0;
    }
    s->state = BOT_BACKOFF;
    s->next_start_mono = now + s->backoff_s;
}

static void *supervisor_main(void *arg) {
    KrunkbotsMod *m = (KrunkbotsMod *)arg;
    while (!m->stop_flag) {
        struct pollfd pfds[MAX_SLOTS];
        int slot_map[MAX_SLOTS];
        int nfds = 0;

        int need_lobby_refresh = 0;
        int need_rss_refresh = 0;
        pid_t rss_pids[MAX_SLOTS];
        uint64_t rss_vals[MAX_SLOTS];
        int rss_slot_count = 0;
        double now = now_mono();
        pthread_mutex_lock(&m->mu);
        for (int i = 0; i < m->slot_count; i++) {
            BotSlot *s = &m->slots[i];
            if (s->pid > 0) {
                int status = 0;
                pid_t r = waitpid(s->pid, &status, WNOHANG);
                if (r == s->pid) reap_slot(m, s, status, now);
            }
            if (!m->stop_flag && s->pid == 0 && s->state == BOT_BACKOFF &&
                now >= s->next_start_mono && s->public_mode && !s->pinned_game[0]) {
                need_lobby_refresh = 1;
            }
        }
        if (now - m->last_rss_mono >= 3.0) {
            need_rss_refresh = 1;
            rss_slot_count = m->slot_count;
            for (int i = 0; i < rss_slot_count; i++) rss_pids[i] = m->slots[i].pid;
        }
        pthread_mutex_unlock(&m->mu);

        if (need_rss_refresh && !m->stop_flag) {
            uint64_t host_rss = read_proc_rss_kb(getpid());
            for (int i = 0; i < rss_slot_count; i++) {
                rss_vals[i] = (rss_pids[i] > 0) ? read_proc_rss_kb(rss_pids[i]) : 0;
            }
            pthread_mutex_lock(&m->mu);
            m->host_rss_kb = host_rss;
            for (int i = 0; i < rss_slot_count && i < m->slot_count; i++) {
                if (rss_pids[i] > 0 && m->slots[i].pid == rss_pids[i]) {
                    m->slots[i].rss_kb = rss_vals[i];
                }
            }
            m->last_rss_mono = now_mono();
            pthread_mutex_unlock(&m->mu);
        }

        if (need_lobby_refresh && !m->stop_flag) {
            refresh_lobby_cache(m, now);
        }

        pthread_mutex_lock(&m->mu);
        now = now_mono();
        for (int i = 0; i < m->slot_count; i++) {
            BotSlot *s = &m->slots[i];
            if (!m->stop_flag && s->pid == 0 && s->state == BOT_BACKOFF && now >= s->next_start_mono) {
                assign_unique_lobby(m, s);
                if (spawn_slot(m, s, now) != 0) {
                    s->assigned_game[0] = '\0';
                    s->next_start_mono = now + m->restart_backoff_s;
                }
            }
            if (s->pipe_fd >= 0 && nfds < MAX_SLOTS) {
                pfds[nfds].fd = s->pipe_fd;
                pfds[nfds].events = POLLIN;
                slot_map[nfds] = i;
                nfds++;
            }
        }
        pthread_mutex_unlock(&m->mu);

        if (nfds > 0) {
            int pr = poll(pfds, (nfds_t)nfds, 200);
            if (pr > 0) {
                pthread_mutex_lock(&m->mu);
                for (int k = 0; k < nfds; k++) {
                    if (pfds[k].revents & (POLLIN | POLLHUP | POLLERR)) {
                        drain_bot_pipe(&m->slots[slot_map[k]]);
                    }
                }
                pthread_mutex_unlock(&m->mu);
            }
        } else {
            struct timespec ts = {0, 100000000L};
            nanosleep(&ts, NULL);
        }
    }

    /* Cleanly terminate all child bots on module destroy. */
    pthread_mutex_lock(&m->mu);
    for (int i = 0; i < m->slot_count; i++) {
        if (m->slots[i].pid > 0) kill(m->slots[i].pid, SIGTERM);
    }
    pthread_mutex_unlock(&m->mu);

    double grace_end = now_mono() + 3.0;
    while (now_mono() < grace_end) {
        int alive = 0;
        pthread_mutex_lock(&m->mu);
        for (int i = 0; i < m->slot_count; i++) {
            BotSlot *s = &m->slots[i];
            if (s->pid > 0) {
                int st = 0;
                if (waitpid(s->pid, &st, WNOHANG) == s->pid) {
                    reap_slot(m, s, st, now_mono());
                } else {
                    alive++;
                }
            }
        }
        pthread_mutex_unlock(&m->mu);
        if (alive == 0) break;
        struct timespec ts = {0, 50000000L};
        nanosleep(&ts, NULL);
    }

    pthread_mutex_lock(&m->mu);
    for (int i = 0; i < m->slot_count; i++) {
        BotSlot *s = &m->slots[i];
        if (s->pid > 0) {
            kill(s->pid, SIGKILL);
            int st = 0;
            waitpid(s->pid, &st, 0);
            reap_slot(m, s, st, now_mono());
        }
    }
    pthread_mutex_unlock(&m->mu);
    return NULL;
}

static size_t format_status_json(KrunkbotsMod *m, char *out, size_t cap) {
    double now = now_mono();
    double uptime_s = now - m->start_mono;
    if (uptime_s < 0.001) uptime_s = 0.001;

    uint64_t host_rss = m->host_rss_kb;
    uint64_t pool_rss = 0;
    int active = 0;
    for (int i = 0; i < m->slot_count; i++) {
        BotSlot *s = &m->slots[i];
        if (s->pid > 0) {
            pool_rss += s->rss_kb;
            active++;
        }
    }

    double recs_per_hr = (double)m->tot_records * 3600.0 / uptime_s;
    double bytes_per_rec = (m->tot_records > 0) ? ((double)m->tot_bytes / (double)m->tot_records) : 0.0;

    char esc_out[512], esc_weights[512];
    json_escape(m->out_dir, esc_out, sizeof(esc_out));
    json_escape(m->weights, esc_weights, sizeof(esc_weights));

    size_t off = 0;
    int w = snprintf(
        out + off, cap - off,
        "{\"service\":\"libhw_krunkbots\",\"mode\":\"holywisp_app_module_v1\","
        "\"host_pid\":%d,\"uptime_s\":%.1f,\"configured_slots\":%d,\"active_bots\":%d,"
        "\"holywisp_rss_kb\":%llu,\"pool_rss_kb\":%llu,\"total_rss_kb\":%llu,"
        "\"total_sessions\":%llu,\"total_records\":%llu,\"total_bytes\":%llu,"
        "\"records_per_hr\":%.1f,\"bytes_per_record\":%.2f,"
        "\"shard_dir\":\"%s\",\"weights_path\":\"%s\",\"bots\":[",
        (int)getpid(), uptime_s, m->slot_count, active,
        (unsigned long long)host_rss, (unsigned long long)pool_rss,
        (unsigned long long)(host_rss + pool_rss),
        (unsigned long long)m->tot_sessions, (unsigned long long)m->tot_records,
        (unsigned long long)m->tot_bytes, recs_per_hr, bytes_per_rec,
        esc_out, esc_weights);
    if (w > 0) off += ((size_t)w < cap - off) ? (size_t)w : (cap - off - 1);

    for (int i = 0; i < m->slot_count && off + 512 < cap; i++) {
        const BotSlot *s = &m->slots[i];
        char safe_proxy[256], esc_proxy[256], esc_game[128], esc_reason[256], esc_shard[600];
        sanitize_url(s->proxy_url, safe_proxy, sizeof(safe_proxy));
        json_escape(safe_proxy, esc_proxy, sizeof(esc_proxy));
        json_escape(s->game_id, esc_game, sizeof(esc_game));
        json_escape(s->end_reason, esc_reason, sizeof(esc_reason));
        json_escape(s->shard_path, esc_shard, sizeof(esc_shard));

        int64_t live_span = s->span_ms;
        if (s->pid > 0 && s->start_mono > 0.0) {
            live_span = (int64_t)((now - s->start_mono) * 1000.0);
        }

        w = snprintf(
            out + off, cap - off,
            "%s{\"slot_id\":\"%s\",\"pid\":%d,\"state\":\"%s\",\"title\":\"%s\","
            "\"egress_ip\":\"%s\",\"proxy\":\"%s\",\"game_id\":\"%s\",\"region\":\"%s\","
            "\"self_sid\":%d,\"peer_count\":%d,\"span_ms\":%lld,\"end_reason\":\"%s\","
            "\"pinned_game\":\"%s\",\"sessions\":%llu,\"rejoins\":%llu,\"restarts\":%llu,"
            "\"captcha_refreshes\":%llu,\"shard_records\":%llu,\"shard_bytes\":%llu,"
            "\"ping_ms\":%.1f,\"fps\":%.1f,\"rss_kb\":%llu,\"shard_path\":\"%s\"}",
            (i > 0) ? "," : "", s->id, (int)s->pid, state_name(s->state), s->title,
            s->egress_ip, esc_proxy, esc_game, s->cur_region,
            s->self_sid, s->peer_count, (long long)live_span, esc_reason,
            s->pinned_game, (unsigned long long)s->sessions, (unsigned long long)s->rejoins,
            (unsigned long long)s->restarts, (unsigned long long)s->captcha_refreshes,
            (unsigned long long)s->shard_records, (unsigned long long)s->shard_bytes,
            s->ping_ms, s->fps, (unsigned long long)s->rss_kb, esc_shard);
        if (w > 0) off += ((size_t)w < cap - off) ? (size_t)w : (cap - off - 1);
    }
    if (off + 4 < cap) {
        w = snprintf(out + off, cap - off, "]}\n");
        if (w > 0) off += ((size_t)w < cap - off) ? (size_t)w : (cap - off - 1);
    }
    return off;
}

static size_t format_metrics_prom(KrunkbotsMod *m, char *out, size_t cap) {
    uint64_t host_rss = m->host_rss_kb;
    uint64_t pool_rss = 0;
    int active = 0;
    for (int i = 0; i < m->slot_count; i++) {
        if (m->slots[i].pid > 0) {
            pool_rss += m->slots[i].rss_kb;
            active++;
        }
    }
    size_t off = 0;
    int w = snprintf(
        out + off, cap - off,
        "hw_krunkbots_uptime_seconds %.1f\n"
        "hw_krunkbots_active_bots %d\n"
        "hw_krunkbots_configured_slots %d\n"
        "hw_krunkbots_host_rss_bytes %llu\n"
        "hw_krunkbots_pool_rss_bytes %llu\n"
        "hw_krunkbots_sessions_total %llu\n"
        "hw_krunkbots_records_total %llu\n"
        "hw_krunkbots_bytes_total %llu\n",
        now_mono() - m->start_mono, active, m->slot_count,
        (unsigned long long)(host_rss * 1024ULL),
        (unsigned long long)(pool_rss * 1024ULL),
        (unsigned long long)m->tot_sessions,
        (unsigned long long)m->tot_records,
        (unsigned long long)m->tot_bytes);
    if (w > 0) off += ((size_t)w < cap - off) ? (size_t)w : (cap - off - 1);
    for (int i = 0; i < m->slot_count && off + 256 < cap; i++) {
        const BotSlot *s = &m->slots[i];
        w = snprintf(
            out + off, cap - off,
            "hw_krunkbots_slot_rss_bytes{slot=\"%s\",egress=\"%s\",state=\"%s\"} %llu\n"
            "hw_krunkbots_slot_peers{slot=\"%s\",region=\"%s\"} %d\n"
            "hw_krunkbots_slot_ping_ms{slot=\"%s\",region=\"%s\"} %.1f\n"
            "hw_krunkbots_slot_fps{slot=\"%s\",region=\"%s\"} %.1f\n",
            s->id, s->egress_ip, state_name(s->state),
            (unsigned long long)(s->rss_kb * 1024ULL),
            s->id, s->cur_region, s->peer_count,
            s->id, s->cur_region, s->ping_ms,
            s->id, s->cur_region, s->fps);
        if (w > 0) off += ((size_t)w < cap - off) ? (size_t)w : (cap - off - 1);
    }
    return off;
}

/* ---- hw_app_module_v1 callbacks ---------------------------------------------------------- */

static pthread_mutex_t g_mod_lifecycle_mu = PTHREAD_MUTEX_INITIALIZER;
static KrunkbotsMod *g_active_mod = NULL;

static void stop_mod_children(KrunkbotsMod *m) {
    if (!m) return;
    m->stop_flag = 1;
    if (m->thread_started) {
        pthread_join(m->sup_thread, NULL);
        m->thread_started = 0;
    }
}

static void *mod_init(const hw_app_host_ctx *host, char *err, size_t err_cap) {
    KrunkbotsMod *m = (KrunkbotsMod *)calloc(1, sizeof(*m));
    if (!m) {
        if (err && err_cap) snprintf(err, err_cap, "out of memory");
        return NULL;
    }
    pthread_mutex_init(&m->mu, NULL);
    const char *cfg_path = (host && host->arg && host->arg[0])
                               ? host->arg
                               : "/home/dev/src/krunkbots/ops/krunkbots-pool.conf";
    if (load_config(m, cfg_path, err, err_cap) != 0) {
        pthread_mutex_destroy(&m->mu);
        free(m);
        return NULL;
    }

    /* Stop any previous instance's children before spawning new ones (prevents reload double-spawn). */
    pthread_mutex_lock(&g_mod_lifecycle_mu);
    if (g_active_mod && g_active_mod != m) {
        stop_mod_children(g_active_mod);
    }
    g_active_mod = m;
    pthread_mutex_unlock(&g_mod_lifecycle_mu);

    ensure_dir(m->out_dir);
    ensure_dir(m->state_dir);
    m->start_mono = now_mono();
    m->host_rss_kb = read_proc_rss_kb(getpid());
    m->last_rss_mono = m->start_mono;
    for (int i = 0; i < m->slot_count; i++) {
        m->slots[i].state = BOT_BACKOFF;
        /* 0.5s initial delay ensures holywisp --check-config exits cleanly without spawning. */
        m->slots[i].next_start_mono = m->start_mono + 0.50 + m->stagger_s * (double)i;
    }

    if (pthread_create(&m->sup_thread, NULL, supervisor_main, m) != 0) {
        pthread_mutex_lock(&g_mod_lifecycle_mu);
        if (g_active_mod == m) g_active_mod = NULL;
        pthread_mutex_unlock(&g_mod_lifecycle_mu);
        if (err && err_cap) snprintf(err, err_cap, "pthread_create failed");
        pthread_mutex_destroy(&m->mu);
        free(m);
        return NULL;
    }
    m->thread_started = 1;
    return m;
}

static int mod_on_http(void *state, const hw_app_http_req *req, hw_app_http_resp *resp) {
    KrunkbotsMod *m = (KrunkbotsMod *)state;
    if (!m || !req || !req->path || !resp) return 0;

    const char *sub = NULL;
    if (strncmp(req->path, "/krunkbots", 10) == 0) {
        sub = req->path + 10;
    } else if (strncmp(req->path, "/_hw/krunkbots", 14) == 0) {
        sub = req->path + 14;
    } else {
        return 0;
    }

    if (strcmp(req->method, "GET") != 0) {
        resp->status = 405;
        copy_str(resp->content_type, sizeof(resp->content_type), "application/json");
        const char *msg = "{\"error\":\"method_not_allowed\"}\n";
        hw_app_http_resp_set_body(resp, msg, strlen(msg));
        return 1;
    }

    if (strcmp(sub, "/healthz") == 0) {
        char buf[256];
        pthread_mutex_lock(&m->mu);
        int active = 0;
        for (int i = 0; i < m->slot_count; i++) {
            if (m->slots[i].pid > 0) active++;
        }
        int n = snprintf(buf, sizeof(buf),
                         "{\"ok\":true,\"mode\":\"holywisp_app_module_v1\",\"uptime_s\":%.1f,"
                         "\"active_bots\":%d,\"configured_slots\":%d}\n",
                         now_mono() - m->start_mono, active, m->slot_count);
        pthread_mutex_unlock(&m->mu);
        resp->status = 200;
        copy_str(resp->content_type, sizeof(resp->content_type), "application/json");
        if (n > 0) hw_app_http_resp_set_body(resp, buf, (size_t)n);
        return 1;
    }

    if (strcmp(sub, "") == 0 || strcmp(sub, "/") == 0 || strcmp(sub, "/status") == 0) {
        char *buf = (char *)malloc(RESP_BUF_CAP);
        if (!buf) return -1;
        pthread_mutex_lock(&m->mu);
        size_t n = format_status_json(m, buf, RESP_BUF_CAP);
        pthread_mutex_unlock(&m->mu);
        resp->status = 200;
        copy_str(resp->content_type, sizeof(resp->content_type), "application/json");
        hw_app_http_resp_set_body(resp, buf, n);
        free(buf);
        return 1;
    }

    if (strcmp(sub, "/metrics") == 0) {
        char *buf = (char *)malloc(RESP_BUF_CAP);
        if (!buf) return -1;
        pthread_mutex_lock(&m->mu);
        size_t n = format_metrics_prom(m, buf, RESP_BUF_CAP);
        pthread_mutex_unlock(&m->mu);
        resp->status = 200;
        copy_str(resp->content_type, sizeof(resp->content_type), "text/plain; version=0.0.4");
        hw_app_http_resp_set_body(resp, buf, n);
        free(buf);
        return 1;
    }

    resp->status = 404;
    copy_str(resp->content_type, sizeof(resp->content_type), "application/json");
    const char *nf = "{\"error\":\"not_found\"}\n";
    hw_app_http_resp_set_body(resp, nf, strlen(nf));
    return 1;
}

static int mod_on_reload(void *state, char *err, size_t err_cap) {
    (void)state;
    (void)err;
    (void)err_cap;
    return 0;
}

static void mod_destroy(void *state) {
    KrunkbotsMod *m = (KrunkbotsMod *)state;
    if (!m) return;
    pthread_mutex_lock(&g_mod_lifecycle_mu);
    if (g_active_mod == m) g_active_mod = NULL;
    pthread_mutex_unlock(&g_mod_lifecycle_mu);
    stop_mod_children(m);
    pthread_mutex_destroy(&m->mu);
    free(m);
}

static const hw_app_module g_mod = {
    .abi_version = HW_APP_ABI_VERSION,
    .name = "krunkbots",
    .default_mounts = { "/krunkbots", "/_hw/krunkbots" },
    .default_mount_count = 2,
    .init = mod_init,
    .on_http = mod_on_http,
    .on_ws = NULL,
    .allow_domain = NULL,
    .on_reload = mod_on_reload,
    .destroy = mod_destroy,
};

const hw_app_module *hw_app_module_v1(void) {
    return &g_mod;
}

int hw_app_health_v1(void *state, char *detail, size_t detail_cap) {
    KrunkbotsMod *m = (KrunkbotsMod *)state;
    if (!m) return -1;
    pthread_mutex_lock(&m->mu);
    int active = 0;
    for (int i = 0; i < m->slot_count; i++) {
        if (m->slots[i].pid > 0) active++;
    }
    int slots = m->slot_count;
    uint64_t recs = m->tot_records;
    pthread_mutex_unlock(&m->mu);
    if (detail && detail_cap) {
        snprintf(detail, detail_cap, "active=%d/%d records=%llu",
                 active, slots, (unsigned long long)recs);
    }
    return (active > 0 || (now_mono() - m->start_mono) < 5.0) ? 0 : 1;
}
