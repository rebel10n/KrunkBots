/* Pure-C11 headless sleeper & telemetry client for KrunkBots (zero Python deps).
 *
 * Modes:
 *   1. Direct KrunkNative binary TCP lobby mode (--host IP --port PORT):
 *      Speaks the real 3-byte big-endian framed binary protocol matching
 *      matched_measure.py: HELLO(1), ENT(3), SPAWN(4), INPUT(5), STATE(6),
 *      NET_CHAT(9), KILL(10), HIT(11), HEALTH(12), LEADERBOARD(14), TIMER(15),
 *      END(16), PING(17), LEAVE(20), SHOT(21), PROJECTILE(22), ERROR(30),
 *      PLAYER_INFO(34), JOIN(72), EXT_PACKET(254).
 *      Collects JSONL telemetry shards (0640 in 0750 dir), prints/writes a
 *      summary JSON, and persists a private 0600 peer-bot registry JSON.
 *
 *   2. HTTP CONNECT proxy + WebSocket upgrade mode (--url ws://...):
 *      Connects via HTTP CONNECT proxy (default http://127.0.0.1:51680) and
 *      sends an optional X-Forwarded-For header on the upgrade request.
 *
 *   3. --self-test:
 *      Tests CONNECT/WS upgrade framing, CRLF rejection, and an ephemeral
 *      loopback mock KrunkNative binary lobby covering all core opcodes.
 */
#define _POSIX_C_SOURCE 200809L
#include <arpa/inet.h>
#include <errno.h>
#include <fcntl.h>
#include <math.h>
#include <netdb.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/time.h>
#include <sys/types.h>
#include <sys/wait.h>
#include <time.h>
#include <unistd.h>

#define DEFAULT_PROXY_URL "http://127.0.0.1:51680"

/* KrunkNative binary lobby opcodes (matching matched_measure.py) */
enum {
    PKT_HELLO = 1,
    PKT_ENT = 3,
    PKT_SPAWN = 4,
    PKT_INPUT = 5,
    PKT_STATE = 6,
    PKT_NET_CHAT = 9,
    PKT_KILL = 10,
    PKT_HIT = 11,
    PKT_HEALTH = 12,
    PKT_LEADERBOARD = 14,
    PKT_TIMER = 15,
    PKT_END = 16,
    PKT_PING = 17,
    PKT_LEAVE = 20,
    PKT_SHOT = 21,
    PKT_PROJECTILE = 22,
    PKT_PROJECTILE_END = 23,
    PKT_ERROR = 30,
    PKT_PLAYER_INFO = 34,
    PKT_SKINS = 35,
    PKT_JOIN = 72,
    PKT_EXT_PACKET = 254
};

#define SPAWN_BASE_LEN 78
#define STATE_V1_LEN   57
#define STATE_V2_LEN   79
#define KILL_LEN       35
#define HEALTH_LEN     17
#define SHOT_LEN       31
#define LEAVE_LEN       4
#define TIMER_LEN       5
#define PINFO_LEN      21
#define MAX_PLAYERS   256
#define MAX_ERRORS     64
#define MAX_WEPS       64
#define SHARD_SCHEMA_VERSION 2
#define SHARD_MAX_SESSION_BYTES (16u * 1024u * 1024u)

enum {
    TITLE_PROFILE_KRUNK = 1,
    TITLE_PROFILE_KRUNKER = 2
};

static int parse_title_arg(const char *s, int *out_profile_id, const char **out_canon) {
    if (!s || !*s) return -1;
    if (strcmp(s, "krunk") == 0 || strcmp(s, "krunk.io") == 0) {
        if (out_profile_id) *out_profile_id = TITLE_PROFILE_KRUNK;
        if (out_canon) *out_canon = "krunk";
        return 0;
    }
    if (strcmp(s, "krunker") == 0 || strcmp(s, "krunker.io") == 0) {
        if (out_profile_id) *out_profile_id = TITLE_PROFILE_KRUNKER;
        if (out_canon) *out_canon = "krunker";
        return 0;
    }
    return -1;
}

static void generate_session_nonce(char out_hex[33]) {
    uint8_t raw[16];
    int got = 0;
    int ufd = open("/dev/urandom", O_RDONLY);
    if (ufd >= 0) {
        ssize_t n = read(ufd, raw, sizeof(raw));
        close(ufd);
        if (n == (ssize_t)sizeof(raw)) got = 1;
    }
    if (!got) {
        struct timespec ts;
        clock_gettime(CLOCK_MONOTONIC, &ts);
        uint64_t a = ((uint64_t)ts.tv_sec << 32) ^ (uint64_t)ts.tv_nsec ^ ((uint64_t)getpid() * 2654435761ULL);
        uint64_t b = a ^ 0x9e3779b97f4a7c15ULL;
        memcpy(raw, &a, 8);
        memcpy(raw + 8, &b, 8);
    }
    static const char hex[] = "0123456789abcdef";
    for (int i = 0; i < 16; i++) {
        out_hex[i * 2] = hex[(raw[i] >> 4) & 0x0f];
        out_hex[i * 2 + 1] = hex[raw[i] & 0x0f];
    }
    out_hex[32] = '\0';
}

static const char LOAD_IN_REFUSAL[] = "Loading the map...";

/* --- Little-endian / big-endian helpers --- */

static uint16_t rd_u16_be(const uint8_t *p) {
    return (uint16_t)(((uint16_t)p[0] << 8) | (uint16_t)p[1]);
}

static void wr_u16_be(uint8_t *p, uint16_t v) {
    p[0] = (uint8_t)((v >> 8) & 0xffu);
    p[1] = (uint8_t)(v & 0xffu);
}

static int32_t rd_i32_le(const uint8_t *p) {
    uint32_t u = (uint32_t)p[0] |
                 ((uint32_t)p[1] << 8) |
                 ((uint32_t)p[2] << 16) |
                 ((uint32_t)p[3] << 24);
    int32_t v;
    memcpy(&v, &u, sizeof(v));
    return v;
}

static void wr_i32_le(uint8_t *p, int32_t v) {
    uint32_t u;
    memcpy(&u, &v, sizeof(u));
    p[0] = (uint8_t)(u & 0xffu);
    p[1] = (uint8_t)((u >> 8) & 0xffu);
    p[2] = (uint8_t)((u >> 16) & 0xffu);
    p[3] = (uint8_t)((u >> 24) & 0xffu);
}

static void wr_u32_le(uint8_t *p, uint32_t u) {
    p[0] = (uint8_t)(u & 0xffu);
    p[1] = (uint8_t)((u >> 8) & 0xffu);
    p[2] = (uint8_t)((u >> 16) & 0xffu);
    p[3] = (uint8_t)((u >> 24) & 0xffu);
}

static float rd_f32_le(const uint8_t *p) {
    uint32_t u = (uint32_t)p[0] |
                 ((uint32_t)p[1] << 8) |
                 ((uint32_t)p[2] << 16) |
                 ((uint32_t)p[3] << 24);
    float f;
    memcpy(&f, &u, sizeof(f));
    return f;
}

static void wr_f32_le(uint8_t *p, float f) {
    uint32_t u;
    memcpy(&u, &f, sizeof(u));
    wr_u32_le(p, u);
}

static void wr_cstr(uint8_t *dst, size_t n, const char *s) {
    memset(dst, 0, n);
    if (!s || n == 0) return;
    size_t slen = strlen(s);
    if (slen >= n) slen = n - 1;
    memcpy(dst, s, slen);
}

static void rd_cstr(const uint8_t *src, size_t n, char *dst, size_t dst_cap) {
    if (dst_cap == 0) return;
    size_t i = 0;
    while (i < n && i + 1 < dst_cap && src[i] != 0) {
        uint8_t c = src[i];
        dst[i] = (c >= 0x20 && c <= 0x7e) ? (char)c : '?';
        i++;
    }
    dst[i] = '\0';
}

static double now_mono_s(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

static double dist3(const float a[3], const float b[3]) {
    double dx = (double)a[0] - (double)b[0];
    double dy = (double)a[1] - (double)b[1];
    double dz = (double)a[2] - (double)b[2];
    return sqrt(dx * dx + dy * dy + dz * dz);
}

static void json_escape(FILE *fp, const char *s) {
    fputc('"', fp);
    for (; s && *s; s++) {
        unsigned char c = (unsigned char)*s;
        if (c == '"' || c == '\\') {
            fputc('\\', fp);
            fputc((int)c, fp);
        } else if (c == '\n') {
            fputs("\\n", fp);
        } else if (c == '\r') {
            fputs("\\r", fp);
        } else if (c == '\t') {
            fputs("\\t", fp);
        } else if (c < 0x20 || c > 0x7e) {
            fprintf(fp, "\\u%04x", c);
        } else {
            fputc((int)c, fp);
        }
    }
    fputc('"', fp);
}

static size_t json_escape_buf(char *dst, size_t cap, const char *s) {
    size_t pos = 0;
    if (cap == 0) return 0;
    if (pos + 1 < cap) dst[pos++] = '"';
    for (; s && *s && pos + 1 < cap; s++) {
        unsigned char c = (unsigned char)*s;
        if (c == '"' || c == '\\') {
            if (pos + 2 >= cap) break;
            dst[pos++] = '\\';
            dst[pos++] = (char)c;
        } else if (c == '\n') {
            if (pos + 2 >= cap) break;
            dst[pos++] = '\\';
            dst[pos++] = 'n';
        } else if (c == '\r') {
            if (pos + 2 >= cap) break;
            dst[pos++] = '\\';
            dst[pos++] = 'r';
        } else if (c == '\t') {
            if (pos + 2 >= cap) break;
            dst[pos++] = '\\';
            dst[pos++] = 't';
        } else if (c < 0x20 || c > 0x7e) {
            if (pos + 6 >= cap) break;
            int n = snprintf(dst + pos, cap - pos, "\\u%04x", c);
            if (n < 0 || (size_t)n >= cap - pos) break;
            pos += (size_t)n;
        } else {
            dst[pos++] = (char)c;
        }
    }
    if (pos + 1 < cap) dst[pos++] = '"';
    dst[pos] = '\0';
    return pos;
}

static int ensure_dir(const char *path, mode_t mode) {
    if (!path || !*path) return -1;
    char tmp[1024];
    size_t len = strlen(path);
    if (len >= sizeof(tmp)) return -1;
    memcpy(tmp, path, len + 1);
    for (char *p = tmp + 1; *p; p++) {
        if (*p == '/') {
            *p = '\0';
            if (mkdir(tmp, mode) != 0 && errno != EEXIST) return -1;
            *p = '/';
        }
    }
    if (mkdir(tmp, mode) != 0 && errno != EEXIST) return -1;
    (void)chmod(tmp, mode);
    return 0;
}

/* --- HTTP CONNECT / WS upgrade helpers --- */

static int has_crlf(const char *s) {
    if (!s) return 0;
    for (; *s; s++) {
        if (*s == '\r' || *s == '\n') return 1;
    }
    return 0;
}

static int parse_host_port(const char *url, char *host, size_t host_cap, int *port, char *path, size_t path_cap) {
    const char *p = strstr(url, "://");
    p = p ? (p + 3) : url;
    const char *slash = strchr(p, '/');
    size_t auth_len = slash ? (size_t)(slash - p) : strlen(p);
    if (slash) snprintf(path, path_cap, "%s", slash);
    else snprintf(path, path_cap, "/");

    const char *colon = memchr(p, ':', auth_len);
    if (colon) {
        size_t hlen = (size_t)(colon - p);
        if (hlen == 0 || hlen >= host_cap) return -1;
        memcpy(host, p, hlen);
        host[hlen] = '\0';
        *port = atoi(colon + 1);
    } else {
        if (auth_len == 0 || auth_len >= host_cap) return -1;
        memcpy(host, p, auth_len);
        host[auth_len] = '\0';
        *port = (strncmp(url, "wss://", 6) == 0 || strncmp(url, "https://", 8) == 0) ? 443 : 80;
    }
    return (*port > 0 && *port <= 65535) ? 0 : -1;
}

static int tcp_connect(const char *host, int port) {
    char port_str[16];
    snprintf(port_str, sizeof(port_str), "%d", port);
    struct addrinfo hints, *res = NULL;
    memset(&hints, 0, sizeof(hints));
    hints.ai_family = AF_UNSPEC;
    hints.ai_socktype = SOCK_STREAM;
    if (getaddrinfo(host, port_str, &hints, &res) != 0) return -1;
    int fd = -1;
    for (struct addrinfo *it = res; it; it = it->ai_next) {
        fd = socket(it->ai_family, it->ai_socktype, it->ai_protocol);
        if (fd < 0) continue;
        if (connect(fd, it->ai_addr, it->ai_addrlen) == 0) break;
        close(fd);
        fd = -1;
    }
    freeaddrinfo(res);
    return fd;
}

static int send_all_bytes(int fd, const uint8_t *buf, size_t len) {
    size_t sent = 0;
    while (sent < len) {
        ssize_t n = send(fd, buf + sent, len - sent, 0);
        if (n < 0) {
            if (errno == EINTR) continue;
            return -1;
        }
        if (n == 0) return -1;
        sent += (size_t)n;
    }
    return 0;
}

static int send_all(int fd, const char *buf, size_t len) {
    return send_all_bytes(fd, (const uint8_t *)buf, len);
}

static int recv_until_hdr_end(int fd, char *out, size_t cap) {
    size_t tot = 0;
    while (tot + 1 < cap) {
        ssize_t n = recv(fd, out + tot, cap - 1 - tot, 0);
        if (n <= 0) return -1;
        tot += (size_t)n;
        out[tot] = '\0';
        if (strstr(out, "\r\n\r\n")) return (int)tot;
    }
    return -1;
}

int build_connect_req(char *out, size_t cap, const char *dst_host, int dst_port) {
    if (has_crlf(dst_host)) return -1;
    return snprintf(out, cap, "CONNECT %s:%d HTTP/1.1\r\nHost: %s:%d\r\n\r\n",
                    dst_host, dst_port, dst_host, dst_port);
}

int build_ws_upgrade_req(char *out, size_t cap, const char *host, int port,
                         const char *path, const char *origin, const char *xff) {
    if (has_crlf(host) || has_crlf(path) || has_crlf(origin) || has_crlf(xff)) return -1;
    int n = snprintf(out, cap,
                     "GET %s HTTP/1.1\r\n"
                     "Host: %s:%d\r\n"
                     "Upgrade: websocket\r\n"
                     "Connection: Upgrade\r\n"
                     "Sec-WebSocket-Key: dGhlIHNhbXBsZSBub25jZQ==\r\n"
                     "Sec-WebSocket-Version: 13\r\n",
                     path, host, port);
    if (n < 0 || (size_t)n >= cap) return -1;
    if (origin && *origin) {
        int m = snprintf(out + n, cap - (size_t)n, "Origin: %s\r\n", origin);
        if (m < 0 || (size_t)(n + m) >= cap) return -1;
        n += m;
    }
    if (xff && *xff) {
        int m = snprintf(out + n, cap - (size_t)n, "X-Forwarded-For: %s\r\n", xff);
        if (m < 0 || (size_t)(n + m) >= cap) return -1;
        n += m;
    }
    int m = snprintf(out + n, cap - (size_t)n, "\r\n");
    if (m < 0 || (size_t)(n + m) >= cap) return -1;
    return n + m;
}

/* --- KrunkNative binary lobby client & telemetry --- */

typedef struct {
    int used;
    int32_t uid;
    int is_you;
    int active;
    int32_t cls;
    int32_t team;
    float hp;
    int32_t max_hp;
    float pos[3];
    float yaw;
    float pitch;
    float anchor_pos[3];
    int has_anchor;
    double first_t;
    double last_move_t;
    double last_state_log_t;
    int64_t last_t_ms;
    int has_last_t_ms;
    uint32_t shard_input_seq;
    double stuck_dur_s;
    int stuck_events;
    double dist_walked;
    char name[32];
    int has_pinfo;
    int32_t account_id;
    int32_t level;
    uint8_t flags;
    char clan[16];
    int shots_first;
    int shot_rays;
} PlayerTrack;

typedef struct {
    double t;
    char msg[128];
} ErrorRec;

typedef struct {
    const char *host;
    int port;
    const char *title;
    int profile_id;
    const char *lobby_id;
    const char *name;
    double duration_s;
    int spectate;
    int respawn;
    const char *out_dir;
    const char *shard_path;
    const char *registry_path;
    const char *summary_path;
    char session_id[64];
} SleeperConfig;

typedef struct {
    int fd;
    uint8_t rx_buf[131072];
    size_t rx_len;
    uint8_t ent_payload[64];
    size_t ent_len;
    int ent_pending;
    double ent_retry_at;

    double t0;
    double elapsed_s;
    int has_me;
    int32_t me_uid;
    int me_dead;
    double me_dead_at;
    double last_ping;
    double last_input;
    double last_respawn;
    double last_sample_t;
    int32_t input_seq;

    PlayerTrack players[MAX_PLAYERS];
    int player_count;

    uint64_t pkt_counts[256];
    int kills_total;
    int bot_kills;
    int bot_kills_on_bots;
    int bot_kills_on_me;
    int world_or_fall_kills;
    int headshots;
    int wallbangs;
    int team_kills;
    int bot_shots_first;
    int bot_shot_rays;
    int shots_by_wep[MAX_WEPS];
    int rays_by_wep[MAX_WEPS];
    int projectiles;
    int pkt_hit_events;
    int hit_events_total;
    int hit_events_on_bots;
    double damage_total;
    double damage_to_bots;
    int probe_hits;
    double probe_damage;
    int has_probe_first_hit;
    double probe_first_hit_s;
    int has_probe_first_kill;
    double probe_first_kill_s;

    int stuck_events_count;
    int clump_samples;
    int clump_hit_samples;
    double min_bot_dist_sum;
    int min_bot_dist_n;

    int has_timer;
    int32_t timer_sec;
    uint8_t timer_is_end;
    int end_events;
    int bot_leaves;

    ErrorRec errors[MAX_ERRORS];
    int error_count;

    FILE *shard_fp;
    int shard_failed;
    size_t shard_bytes;
    uint64_t shard_records;
    uint64_t dropped_samples;
    char session_nonce[33];
    const char *title;
    int profile_id;
    const char *match_id;
} SleeperState;

static int shard_write_line(SleeperState *st, const char *line, size_t len) {
    if (!st->shard_fp || st->shard_failed) {
        st->dropped_samples++;
        return 0;
    }
    if (st->shard_bytes + len > SHARD_MAX_SESSION_BYTES) {
        st->shard_failed = 1;
        st->dropped_samples++;
        return 0;
    }
    if (fwrite(line, 1, len, st->shard_fp) != len) {
        st->shard_failed = 1;
        st->dropped_samples++;
        return 0;
    }
    st->shard_bytes += len;
    st->shard_records++;
    return 1;
}

static int kn_send_pkt(int fd, uint8_t type, const uint8_t *payload, uint16_t len) {
    uint8_t frame[3 + 1024];
    if (len > 1024) return -1;
    frame[0] = type;
    wr_u16_be(frame + 1, len);
    if (len > 0 && payload) memcpy(frame + 3, payload, len);
    return send_all_bytes(fd, frame, (size_t)3 + (size_t)len);
}

static int kn_send_hello_v1(int fd) {
    const uint8_t p[3] = {1, 0, 0};
    return kn_send_pkt(fd, PKT_HELLO, p, sizeof(p));
}

static int kn_send_join(int fd, const char *name) {
    uint8_t p[512];
    memset(p, 0, sizeof(p));
    wr_cstr(p + 464, 31, name ? name : "sleeper_c11");
    return kn_send_pkt(fd, PKT_JOIN, p, sizeof(p));
}

static size_t build_ent_payload(uint8_t out[58], int32_t class_index, int spectate) {
    memset(out, 0, 58);
    wr_i32_le(out + 0, class_index);
    for (int i = 0; i < 8; i++) wr_i32_le(out + 4 + i * 4, -1);
    out[36] = spectate ? 1 : 0;
    out[37] = 1;
    wr_i32_le(out + 38, 0);
    wr_i32_le(out + 42, -1);
    wr_i32_le(out + 46, -1);
    wr_i32_le(out + 50, -1);
    wr_f32_le(out + 54, 1.0f);
    return 58;
}

static int kn_send_ent(SleeperState *st, int32_t class_index, int spectate) {
    st->ent_len = build_ent_payload(st->ent_payload, class_index, spectate);
    st->ent_pending = 1;
    st->ent_retry_at = 0.0;
    return kn_send_pkt(st->fd, PKT_ENT, st->ent_payload, (uint16_t)st->ent_len);
}

static int kn_send_ping(int fd, uint32_t ms) {
    uint8_t p[4];
    wr_u32_le(p, ms);
    return kn_send_pkt(fd, PKT_PING, p, sizeof(p));
}

static int kn_send_input(int fd, int32_t seq) {
    uint8_t p[24];
    memset(p, 0, sizeof(p));
    wr_i32_le(p + 0, seq);
    wr_i32_le(p + 4, -1);
    wr_f32_le(p + 8, 1.0f / 60.0f);
    wr_f32_le(p + 12, 0.0f);
    float yaw = (float)fmod((double)seq * 0.05, 6.28318);
    wr_f32_le(p + 16, yaw);
    return kn_send_pkt(fd, PKT_INPUT, p, sizeof(p));
}

static PlayerTrack *find_player(SleeperState *st, int32_t uid) {
    for (int i = 0; i < st->player_count; i++) {
        if (st->players[i].used && st->players[i].uid == uid) return &st->players[i];
    }
    return NULL;
}

static PlayerTrack *get_or_add_player(SleeperState *st, int32_t uid, double dt) {
    PlayerTrack *p = find_player(st, uid);
    if (p) return p;
    for (int i = 0; i < st->player_count; i++) {
        if (!st->players[i].used) {
            p = &st->players[i];
            memset(p, 0, sizeof(*p));
            p->used = 1;
            p->uid = uid;
            p->cls = -1;
            p->team = -1;
            p->first_t = dt;
            p->last_move_t = dt;
            return p;
        }
    }
    if (st->player_count >= MAX_PLAYERS) return NULL;
    p = &st->players[st->player_count++];
    memset(p, 0, sizeof(*p));
    p->used = 1;
    p->uid = uid;
    p->cls = -1;
    p->team = -1;
    p->first_t = dt;
    p->last_move_t = dt;
    return p;
}

static int is_bot_uid(const SleeperState *st, int32_t uid) {
    if (st->has_me && uid == st->me_uid) return 0;
    for (int i = 0; i < st->player_count; i++) {
        if (st->players[i].used && st->players[i].uid == uid && !st->players[i].is_you) {
            return 1;
        }
    }
    return 0;
}

static int contains_bytes(const uint8_t *hay, size_t hlen, const char *needle) {
    size_t nlen = strlen(needle);
    if (nlen == 0 || hlen < nlen) return 0;
    for (size_t i = 0; i + nlen <= hlen; i++) {
        if (memcmp(hay + i, needle, nlen) == 0) return 1;
    }
    return 0;
}

static void on_kn_packet(SleeperState *st, uint8_t t, const uint8_t *payload, uint16_t n, double dt) {
    st->pkt_counts[t]++;

    if (st->ent_pending) {
        if ((t == PKT_NET_CHAT && contains_bytes(payload, n, LOAD_IN_REFUSAL)) ||
            (t == PKT_EXT_PACKET && n >= 2 && payload[0] == 0x33 && payload[1] == 0x80)) {
            st->ent_retry_at = now_mono_s() + 0.3;
        }
    }

    if (t == PKT_ERROR) {
        char msg[128];
        size_t mlen = (n > 8) ? (size_t)(n - 8) : (size_t)n;
        rd_cstr(payload, mlen, msg, sizeof(msg));
        if (st->error_count < MAX_ERRORS) {
            st->errors[st->error_count].t = dt;
            snprintf(st->errors[st->error_count].msg, sizeof(st->errors[st->error_count].msg), "%s", msg);
            st->error_count++;
        }
        if (st->shard_fp && !st->shard_failed) {
            char esc[384], sbuf[640];
            json_escape_buf(esc, sizeof(esc), msg);
            int slen = snprintf(sbuf, sizeof(sbuf), "{\"ev\":\"error\",\"t\":%.3f,\"msg\":%s}\n", dt, esc);
            if (slen > 0 && (size_t)slen < sizeof(sbuf)) {
                (void)shard_write_line(st, sbuf, (size_t)slen);
            }
        }
    } else if (t == PKT_SPAWN && n >= SPAWN_BASE_LEN) {
        int32_t uid = rd_i32_le(payload + 0);
        uint8_t is_you = payload[4];
        uint8_t active = payload[5];
        int32_t cls = rd_i32_le(payload + 6);
        int32_t team = rd_i32_le(payload + 10);
        float hp = rd_f32_le(payload + 14);
        int32_t max_hp = rd_i32_le(payload + 18);
        float pos[3] = {rd_f32_le(payload + 22), rd_f32_le(payload + 26), rd_f32_le(payload + 30)};
        char name[32];
        rd_cstr(payload + 42, 32, name, sizeof(name));

        PlayerTrack *p = get_or_add_player(st, uid, dt);
        if (p) {
            if (!p->name[0] && name[0]) snprintf(p->name, sizeof(p->name), "%s", name);
            p->is_you = is_you ? 1 : p->is_you;
            p->active = active ? 1 : 0;
            p->cls = cls;
            p->team = team;
            p->hp = hp;
            p->max_hp = max_hp;
            memcpy(p->pos, pos, sizeof(pos));
            if (active) {
                memcpy(p->anchor_pos, pos, sizeof(pos));
                p->has_anchor = 1;
                p->last_move_t = dt;
            }
        }
        if (is_you) {
            st->has_me = 1;
            st->me_uid = uid;
            if (active) {
                st->me_dead = 0;
                st->ent_retry_at = 0.0;
            }
        }
        if (st->shard_fp && !st->shard_failed) {
            char esc[192], sbuf[512];
            json_escape_buf(esc, sizeof(esc), name);
            int slen = snprintf(
                sbuf, sizeof(sbuf),
                "{\"ev\":\"spawn\",\"t\":%.3f,\"uid\":%d,\"is_you\":%d,\"active\":%d,"
                "\"class\":%d,\"team\":%d,\"hp\":%.1f,\"max_hp\":%d,\"pos\":[%.2f,%.2f,%.2f],\"name\":%s}\n",
                dt, uid, (int)is_you, (int)active, cls, team, hp, max_hp, pos[0], pos[1], pos[2], esc);
            if (slen > 0 && (size_t)slen < sizeof(sbuf)) {
                (void)shard_write_line(st, sbuf, (size_t)slen);
            }
        }
    } else if (t == PKT_PLAYER_INFO && n >= PINFO_LEN) {
        int32_t uid = rd_i32_le(payload + 0);
        int32_t acc = rd_i32_le(payload + 4);
        int32_t lvl = rd_i32_le(payload + 8);
        uint8_t flags = payload[12];
        char clan[16];
        rd_cstr(payload + 13, 8, clan, sizeof(clan));
        PlayerTrack *p = get_or_add_player(st, uid, dt);
        if (p) {
            p->has_pinfo = 1;
            p->account_id = acc;
            p->level = lvl;
            p->flags = flags;
            snprintf(p->clan, sizeof(p->clan), "%s", clan);
        }
        if (st->shard_fp && !st->shard_failed) {
            char esc[128], sbuf[512];
            json_escape_buf(esc, sizeof(esc), clan);
            int slen = snprintf(
                sbuf, sizeof(sbuf),
                "{\"ev\":\"player_info\",\"t\":%.3f,\"uid\":%d,\"account_id\":%d,\"level\":%d,\"flags\":%u,\"clan\":%s}\n",
                dt, uid, acc, lvl, (unsigned)flags, esc);
            if (slen > 0 && (size_t)slen < sizeof(sbuf)) {
                (void)shard_write_line(st, sbuf, (size_t)slen);
            }
        }
    } else if (t == PKT_LEAVE && n >= LEAVE_LEN) {
        int32_t uid = rd_i32_le(payload + 0);
        if (!st->has_me || uid != st->me_uid) st->bot_leaves++;
        PlayerTrack *p = find_player(st, uid);
        if (p) {
            p->active = 0;
            p->has_anchor = 0;
            if (!p->is_you) {
                p->used = 0;
            }
        }
        if (st->shard_fp && !st->shard_failed) {
            char sbuf[128];
            int slen = snprintf(sbuf, sizeof(sbuf), "{\"ev\":\"leave\",\"t\":%.3f,\"uid\":%d}\n", dt, uid);
            if (slen > 0 && (size_t)slen < sizeof(sbuf)) {
                (void)shard_write_line(st, sbuf, (size_t)slen);
            }
        }
    } else if (t == PKT_STATE && n >= STATE_V1_LEN) {
        int32_t uid = rd_i32_le(payload + 0);
        uint8_t active = payload[8];
        float pos[3] = {rd_f32_le(payload + 13), rd_f32_le(payload + 17), rd_f32_le(payload + 21)};
        float vel[3] = {rd_f32_le(payload + 25), rd_f32_le(payload + 29), rd_f32_le(payload + 33)};
        float yaw = rd_f32_le(payload + 37);
        float pitch = rd_f32_le(payload + 41);
        (void)STATE_V2_LEN;
        if (!isfinite(pos[0]) || !isfinite(pos[1]) || !isfinite(pos[2]) ||
            !isfinite(vel[0]) || !isfinite(vel[1]) || !isfinite(vel[2]) ||
            !isfinite(yaw) || !isfinite(pitch)) {
            st->dropped_samples++;
            return;
        }
        PlayerTrack *p = get_or_add_player(st, uid, dt);
        if (p) {
            if (p->active && active) {
                double d = dist3(p->pos, pos);
                if (d < 200.0 && isfinite(d)) p->dist_walked += d;
            }
            memcpy(p->pos, pos, sizeof(pos));
            p->yaw = yaw;
            p->pitch = pitch;
            p->active = active ? 1 : 0;
            if (active) {
                if (!p->has_anchor || dist3(p->anchor_pos, pos) > 10.0) {
                    memcpy(p->anchor_pos, pos, sizeof(pos));
                    p->has_anchor = 1;
                    p->last_move_t = dt;
                } else if (dt - p->last_move_t >= 5.0 && (!st->has_me || uid != st->me_uid)) {
                    double dur = dt - p->last_move_t;
                    p->stuck_dur_s += dur;
                    p->stuck_events++;
                    st->stuck_events_count++;
                    p->last_move_t = dt;
                    if (st->shard_fp && !st->shard_failed) {
                        char sbuf[512];
                        int slen = snprintf(
                            sbuf, sizeof(sbuf),
                            "{\"ev\":\"stuck\",\"schema_version\":%d,\"title\":\"%s\",\"profile_id\":%d,"
                            "\"t\":%.3f,\"uid\":%d,\"dur_s\":%.2f,\"pos\":[%.1f,%.1f,%.1f]}\n",
                            SHARD_SCHEMA_VERSION,
                            st->title ? st->title : "krunk",
                            st->profile_id ? st->profile_id : TITLE_PROFILE_KRUNK,
                            dt, uid, dur, pos[0], pos[1], pos[2]);
                        if (slen > 0 && (size_t)slen < sizeof(sbuf)) {
                            (void)shard_write_line(st, sbuf, (size_t)slen);
                        }
                    }
                }
                if (st->shard_fp && !st->shard_failed &&
                    (!p->has_last_t_ms || dt - p->last_state_log_t >= 0.25)) {
                    double client_dt_ms = p->has_last_t_ms ? (dt - p->last_state_log_t) * 1000.0 : 33.33;
                    if (!isfinite(client_dt_ms) || client_dt_ms <= 0.0) client_dt_ms = 33.33;
                    int64_t t_ms = (int64_t)llround(dt * 1000.0);
                    if (p->has_last_t_ms && t_ms <= p->last_t_ms) {
                        t_ms = p->last_t_ms + 1;
                    }
                    float hp_val = isfinite(p->hp) ? p->hp : 100.0f;
                    p->last_t_ms = t_ms;
                    p->has_last_t_ms = 1;
                    p->last_state_log_t = dt;
                    p->shard_input_seq++;

                    char sbuf[1024];
                    int slen = snprintf(
                        sbuf, sizeof(sbuf),
                        "{\"ev\":\"state\",\"schema_version\":%d,\"title\":\"%s\",\"profile_id\":%d,"
                        "\"match_id\":\"%s\",\"round_id\":\"r0\",\"player_id\":%d,\"uid\":%d,"
                        "\"t\":%.3f,\"t_ms\":%lld,\"input_seq\":%u,\"client_dt_ms\":%.2f,\"active\":1,"
                        "\"pos\":[%.2f,%.2f,%.2f],\"vel\":[%.2f,%.2f,%.2f],"
                        "\"yaw\":%.4f,\"pitch\":%.4f,\"hp\":%.1f,"
                        "\"session_nonce\":\"%s\",\"dropped_samples\":%llu,"
                        "\"human_proof\":{\"attested_env\":false,\"origin_verified\":false,"
                        "\"crypto_verified\":false,\"attestation_kind\":\"c11_sleeper_client\","
                        "\"session_nonce\":\"%s\"}}\n",
                        SHARD_SCHEMA_VERSION,
                        st->title ? st->title : "krunk",
                        st->profile_id ? st->profile_id : TITLE_PROFILE_KRUNK,
                        st->match_id ? st->match_id : "kn-lobby",
                        uid, uid, dt, (long long)t_ms, (unsigned)p->shard_input_seq, client_dt_ms,
                        pos[0], pos[1], pos[2], vel[0], vel[1], vel[2],
                        yaw, pitch, hp_val,
                        st->session_nonce, (unsigned long long)st->dropped_samples,
                        st->session_nonce);
                    if (slen > 0 && (size_t)slen < sizeof(sbuf)) {
                        (void)shard_write_line(st, sbuf, (size_t)slen);
                    }
                }
            } else {
                p->has_anchor = 0;
            }
        }
    } else if (t == PKT_HIT) {
        st->pkt_hit_events++;
        if (st->shard_fp && !st->shard_failed) {
            char sbuf[128];
            int slen = snprintf(sbuf, sizeof(sbuf), "{\"ev\":\"hit\",\"t\":%.3f,\"len\":%u}\n", dt, (unsigned)n);
            if (slen > 0 && (size_t)slen < sizeof(sbuf)) {
                (void)shard_write_line(st, sbuf, (size_t)slen);
            }
        }
    } else if (t == PKT_HEALTH && n >= HEALTH_LEN) {
        int32_t uid = rd_i32_le(payload + 0);
        float hp = rd_f32_le(payload + 4);
        uint8_t has_src = payload[8];
        float sx = rd_f32_le(payload + 9);
        float sz = rd_f32_le(payload + 13);
        PlayerTrack *p = get_or_add_player(st, uid, dt);
        if (p) {
            float prev = p->hp;
            p->hp = hp;
            if (prev > 0.0f && hp < prev && isfinite(prev) && isfinite(hp)) {
                double dmg = (double)(prev - hp);
                st->hit_events_total++;
                st->damage_total += dmg;
                if (is_bot_uid(st, uid)) {
                    st->hit_events_on_bots++;
                    st->damage_to_bots += dmg;
                }
                if (st->has_me && uid == st->me_uid) {
                    st->probe_hits++;
                    st->probe_damage += dmg;
                    if (!st->has_probe_first_hit) {
                        st->has_probe_first_hit = 1;
                        st->probe_first_hit_s = dt;
                    }
                }
                if (st->shard_fp && !st->shard_failed) {
                    char sbuf[256];
                    int slen = snprintf(
                        sbuf, sizeof(sbuf),
                        "{\"ev\":\"health_dmg\",\"t\":%.3f,\"victim\":%d,\"hp\":%.1f,\"dmg\":%.1f,"
                        "\"has_src\":%d,\"sx\":%.1f,\"sz\":%.1f}\n",
                        dt, uid, hp, dmg, (int)has_src, sx, sz);
                    if (slen > 0 && (size_t)slen < sizeof(sbuf)) {
                        (void)shard_write_line(st, sbuf, (size_t)slen);
                    }
                }
            }
        }
    } else if (t == PKT_SHOT && n >= SHOT_LEN) {
        int32_t uid = rd_i32_le(payload + 0);
        int32_t wep = rd_i32_le(payload + 4);
        float hx = rd_f32_le(payload + 8);
        float hy = rd_f32_le(payload + 12);
        float hz = rd_f32_le(payload + 16);
        uint8_t first = payload[30];
        PlayerTrack *p = get_or_add_player(st, uid, dt);
        if (p) {
            p->shot_rays++;
            if (first) p->shots_first++;
        }
        if (is_bot_uid(st, uid)) {
            st->bot_shot_rays++;
            if (wep >= 0 && wep < MAX_WEPS) st->rays_by_wep[wep]++;
            if (first) {
                st->bot_shots_first++;
                if (wep >= 0 && wep < MAX_WEPS) st->shots_by_wep[wep]++;
            }
        }
        if (st->shard_fp && !st->shard_failed && first) {
            char sbuf[256];
            int slen = snprintf(
                sbuf, sizeof(sbuf),
                "{\"ev\":\"shot\",\"t\":%.3f,\"uid\":%d,\"wep\":%d,\"hit\":[%.1f,%.1f,%.1f]}\n",
                dt, uid, wep, hx, hy, hz);
            if (slen > 0 && (size_t)slen < sizeof(sbuf)) {
                (void)shard_write_line(st, sbuf, (size_t)slen);
            }
        }
    } else if (t == PKT_PROJECTILE) {
        st->projectiles++;
    } else if (t == PKT_KILL && n >= KILL_LEN) {
        int32_t vic = rd_i32_le(payload + 0);
        int32_t kil = rd_i32_le(payload + 4);
        int32_t wep = rd_i32_le(payload + 8);
        uint8_t hs = payload[12];
        uint8_t wb = payload[13];
        uint8_t fists = payload[14];
        PlayerTrack *kp = find_player(st, kil);
        PlayerTrack *vp = find_player(st, vic);
        int is_tk = (kil != -1 && kil != vic && kp && vp && kp->team != 0 && kp->team == vp->team);

        st->kills_total++;
        if (kil == -1) st->world_or_fall_kills++;
        if (is_bot_uid(st, kil)) {
            st->bot_kills++;
            if (is_bot_uid(st, vic)) st->bot_kills_on_bots++;
            if (st->has_me && vic == st->me_uid) st->bot_kills_on_me++;
        }
        if (hs) st->headshots++;
        if (wb) st->wallbangs++;
        if (is_tk) st->team_kills++;
        if (st->has_me && vic == st->me_uid) {
            st->me_dead = 1;
            st->me_dead_at = dt;
            if (!st->has_probe_first_kill) {
                st->has_probe_first_kill = 1;
                st->probe_first_kill_s = dt;
            }
        }
        if (st->shard_fp && !st->shard_failed) {
            char sbuf[256];
            int slen = snprintf(
                sbuf, sizeof(sbuf),
                "{\"ev\":\"kill\",\"t\":%.3f,\"victim\":%d,\"killer\":%d,\"wep\":%d,"
                "\"hs\":%d,\"wb\":%d,\"fists\":%d,\"tk\":%d}\n",
                dt, vic, kil, wep, (int)hs, (int)wb, (int)fists, is_tk);
            if (slen > 0 && (size_t)slen < sizeof(sbuf)) {
                (void)shard_write_line(st, sbuf, (size_t)slen);
            }
        }
    } else if (t == PKT_TIMER && n >= TIMER_LEN) {
        st->has_timer = 1;
        st->timer_sec = rd_i32_le(payload + 0);
        st->timer_is_end = payload[4];
    } else if (t == PKT_END) {
        st->end_events++;
        if (st->shard_fp && !st->shard_failed) {
            char sbuf[128];
            int slen = snprintf(sbuf, sizeof(sbuf), "{\"ev\":\"end\",\"t\":%.3f}\n", dt);
            if (slen > 0 && (size_t)slen < sizeof(sbuf)) {
                (void)shard_write_line(st, sbuf, (size_t)slen);
            }
        }
    }
}

static int kn_pump(SleeperState *st) {
    double now = now_mono_s();
    double dt = now - st->t0;
    if (st->ent_pending && st->ent_retry_at > 0.0 && now >= st->ent_retry_at) {
        st->ent_retry_at = 0.0;
        if (kn_send_pkt(st->fd, PKT_ENT, st->ent_payload, (uint16_t)st->ent_len) != 0) return -1;
    }

    if (st->rx_len >= sizeof(st->rx_buf)) return -1;
    ssize_t r = recv(st->fd, st->rx_buf + st->rx_len, sizeof(st->rx_buf) - st->rx_len, 0);
    if (r < 0) {
        if (errno == EAGAIN || errno == EWOULDBLOCK || errno == EINTR) return 1;
        return -1;
    }
    if (r == 0) return 0;
    st->rx_len += (size_t)r;

    size_t off = 0;
    while (st->rx_len - off >= 3) {
        uint8_t type = st->rx_buf[off];
        uint16_t plen = rd_u16_be(st->rx_buf + off + 1);
        if (st->rx_len - off < (size_t)3 + (size_t)plen) break;
        on_kn_packet(st, type, st->rx_buf + off + 3, plen, dt);
        off += (size_t)3 + (size_t)plen;
    }
    if (off > 0) {
        size_t rem = st->rx_len - off;
        if (rem > 0) memmove(st->rx_buf, st->rx_buf + off, rem);
        st->rx_len = rem;
    }
    return 1;
}

static int write_registry_0600(const SleeperConfig *cfg, const SleeperState *st) {
    if (!cfg->registry_path || !*cfg->registry_path) return 0;
    char tmp_path[1100];
    snprintf(tmp_path, sizeof(tmp_path), "%s.tmp", cfg->registry_path);
    int fd = open(tmp_path, O_CREAT | O_TRUNC | O_WRONLY | O_NOFOLLOW, 0600);
    if (fd < 0) {
        perror("open registry tmp");
        return -1;
    }
    (void)fchmod(fd, 0600);
    FILE *fp = fdopen(fd, "w");
    if (!fp) {
        close(fd);
        unlink(tmp_path);
        return -1;
    }

    int server_cnt = 0, fleet_cnt = 0, total = 0;
    for (int i = 0; i < st->player_count; i++) {
        if (!st->players[i].used) continue;
        total++;
        if (st->players[i].is_you) fleet_cnt++;
        else server_cnt++;
    }

    fprintf(fp, "{\n");
    fprintf(fp, "  \"schema_version\": 1,\n");
    fprintf(fp, "  \"entry_count\": %d,\n", total);
    fprintf(fp, "  \"server_bot_count\": %d,\n", server_cnt);
    fprintf(fp, "  \"fleet_bot_count\": %d,\n", fleet_cnt);
    fprintf(fp, "  \"entries\": [\n");
    int emitted = 0;
    for (int i = 0; i < st->player_count; i++) {
        const PlayerTrack *p = &st->players[i];
        if (!p->used) continue;
        if (emitted > 0) fprintf(fp, ",\n");
        emitted++;
        fprintf(fp, "    {\n");
        fprintf(fp, "      \"lobby_id\": ");
        json_escape(fp, cfg->lobby_id);
        fprintf(fp, ",\n      \"port\": %d,\n", cfg->port);
        fprintf(fp, "      \"player_uid\": %d,\n", p->uid);
        fprintf(fp, "      \"session_id\": ");
        json_escape(fp, cfg->session_id);
        fprintf(fp, ",\n      \"bot_kind\": \"%s\",\n", p->is_you ? "fleet" : "server");
        fprintf(fp, "      \"name\": ");
        json_escape(fp, p->name);
        fprintf(fp, ",\n      \"player_class\": %d,\n", p->cls);
        fprintf(fp, "      \"archetype\": \"%s\"\n", p->is_you ? "c11_sleeper" : "server_nextbot");
        fprintf(fp, "    }");
    }
    fprintf(fp, "\n  ]\n}\n");
    if (fflush(fp) != 0 || fclose(fp) != 0) {
        unlink(tmp_path);
        return -1;
    }
    (void)chmod(tmp_path, 0600);
    if (rename(tmp_path, cfg->registry_path) != 0) {
        perror("rename registry");
        unlink(tmp_path);
        return -1;
    }
    return 0;
}

static void write_summary_json(FILE *fp, const SleeperConfig *cfg, const SleeperState *st) {
    int bot_spawned = 0, stuck_bots = 0;
    double stuck_dur_total = 0.0;
    for (int i = 0; i < st->player_count; i++) {
        const PlayerTrack *p = &st->players[i];
        if (!p->used || p->is_you) continue;
        bot_spawned++;
        if (p->stuck_events > 0) {
            stuck_bots++;
            stuck_dur_total += p->stuck_dur_s;
        }
    }

    fprintf(fp, "{");
    fprintf(fp, "\"schema_version\":%d", SHARD_SCHEMA_VERSION);
    fprintf(fp, ",\"title\":"); json_escape(fp, cfg->title ? cfg->title : "krunk");
    fprintf(fp, ",\"profile_id\":%d", cfg->profile_id ? cfg->profile_id : TITLE_PROFILE_KRUNK);
    fprintf(fp, ",\"session_nonce\":"); json_escape(fp, st->session_nonce);
    fprintf(fp, ",\"shard_records\":%llu,\"dropped_samples\":%llu",
            (unsigned long long)st->shard_records, (unsigned long long)st->dropped_samples);
    fprintf(fp, ",\"host\":"); json_escape(fp, cfg->host);
    fprintf(fp, ",\"port\":%d", cfg->port);
    fprintf(fp, ",\"lobby_id\":"); json_escape(fp, cfg->lobby_id);
    fprintf(fp, ",\"elapsed_s\":%.2f", st->elapsed_s);
    fprintf(fp, ",\"bot_count_spawned\":%d", bot_spawned);
    fprintf(fp, ",\"bot_classes\":[");
    int first = 1;
    for (int i = 0; i < st->player_count; i++) {
        if (!st->players[i].used || st->players[i].is_you) continue;
        if (!first) fputc(',', fp);
        first = 0;
        fprintf(fp, "%d", st->players[i].cls);
    }
    fprintf(fp, "],\"kills_total\":%d,\"bot_kills\":%d,\"bot_kills_on_bots\":%d,\"bot_kills_on_me\":%d",
            st->kills_total, st->bot_kills, st->bot_kills_on_bots, st->bot_kills_on_me);
    fprintf(fp, ",\"world_or_fall_kills\":%d,\"headshots\":%d,\"wallbangs\":%d,\"team_kills\":%d",
            st->world_or_fall_kills, st->headshots, st->wallbangs, st->team_kills);
    fprintf(fp, ",\"bot_shots_first\":%d,\"bot_shot_rays\":%d", st->bot_shots_first, st->bot_shot_rays);
    if (st->bot_shots_first > 0) {
        fprintf(fp, ",\"rays_per_shot\":%.3f", (double)st->bot_shot_rays / (double)st->bot_shots_first);
    } else {
        fprintf(fp, ",\"rays_per_shot\":null");
    }
    fprintf(fp, ",\"projectiles\":%d,\"pkt_hit_events\":%d,\"hit_events_total\":%d,\"hit_events_on_bots\":%d",
            st->projectiles, st->pkt_hit_events, st->hit_events_total, st->hit_events_on_bots);
    if (st->bot_shots_first > 0) {
        fprintf(fp, ",\"hit_rate_per_shot_pct\":%.2f", 100.0 * (double)st->hit_events_total / (double)st->bot_shots_first);
    } else {
        fprintf(fp, ",\"hit_rate_per_shot_pct\":null");
    }
    if (st->bot_shot_rays > 0) {
        fprintf(fp, ",\"hit_rate_per_ray_pct\":%.2f", 100.0 * (double)st->hit_events_total / (double)st->bot_shot_rays);
    } else {
        fprintf(fp, ",\"hit_rate_per_ray_pct\":null");
    }
    fprintf(fp, ",\"damage_total\":%.1f,\"damage_to_bots\":%.1f", st->damage_total, st->damage_to_bots);
    fprintf(fp, ",\"probe_hits\":%d,\"probe_damage\":%.1f", st->probe_hits, st->probe_damage);
    if (st->has_probe_first_hit) fprintf(fp, ",\"probe_first_hit_s\":%.3f", st->probe_first_hit_s);
    else fprintf(fp, ",\"probe_first_hit_s\":null");
    if (st->has_probe_first_kill) fprintf(fp, ",\"probe_first_kill_s\":%.3f", st->probe_first_kill_s);
    else fprintf(fp, ",\"probe_first_kill_s\":null");
    fprintf(fp, ",\"stuck_bots_count\":%d,\"stuck_events_count\":%d,\"stuck_duration_total_s\":%.2f",
            stuck_bots, st->stuck_events_count, stuck_dur_total);
    fprintf(fp, ",\"stuck_duration_by_bot\":{");
    first = 1;
    for (int i = 0; i < st->player_count; i++) {
        const PlayerTrack *p = &st->players[i];
        if (!p->used || p->is_you || p->stuck_events == 0) continue;
        if (!first) fputc(',', fp);
        first = 0;
        json_escape(fp, p->name[0] ? p->name : "bot");
        fprintf(fp, ":%.2f", p->stuck_dur_s);
    }
    fprintf(fp, "}");
    if (st->min_bot_dist_n > 0) {
        fprintf(fp, ",\"avg_nearest_bot_dist\":%.1f", st->min_bot_dist_sum / (double)st->min_bot_dist_n);
    } else {
        fprintf(fp, ",\"avg_nearest_bot_dist\":null");
    }
    fprintf(fp, ",\"shots_by_wep\":{");
    first = 1;
    for (int w = 0; w < MAX_WEPS; w++) {
        if (st->shots_by_wep[w] == 0) continue;
        if (!first) fputc(',', fp);
        first = 0;
        fprintf(fp, "\"%d\":%d", w, st->shots_by_wep[w]);
    }
    fprintf(fp, "},\"rays_by_wep\":{");
    first = 1;
    for (int w = 0; w < MAX_WEPS; w++) {
        if (st->rays_by_wep[w] == 0) continue;
        if (!first) fputc(',', fp);
        first = 0;
        fprintf(fp, "\"%d\":%d", w, st->rays_by_wep[w]);
    }
    fprintf(fp, "}");
    if (st->has_timer) fprintf(fp, ",\"timer_last\":[%d,%u]", st->timer_sec, (unsigned)st->timer_is_end);
    else fprintf(fp, ",\"timer_last\":null");
    fprintf(fp, ",\"end_events\":%d,\"bot_leaves\":%d", st->end_events, st->bot_leaves);
    fprintf(fp, ",\"pkt_counts\":{");
    first = 1;
    const int tracked_ops[] = {PKT_HELLO, PKT_ENT, PKT_SPAWN, PKT_STATE, PKT_KILL, PKT_HIT, PKT_HEALTH, PKT_TIMER, PKT_END, PKT_LEAVE, PKT_SHOT, PKT_PROJECTILE, PKT_ERROR, PKT_PLAYER_INFO, PKT_JOIN};
    for (size_t i = 0; i < sizeof(tracked_ops) / sizeof(tracked_ops[0]); i++) {
        int op = tracked_ops[i];
        if (st->pkt_counts[op] == 0) continue;
        if (!first) fputc(',', fp);
        first = 0;
        fprintf(fp, "\"%d\":%llu", op, (unsigned long long)st->pkt_counts[op]);
    }
    fprintf(fp, "},\"errors\":[");
    for (int i = 0; i < st->error_count; i++) {
        if (i > 0) fputc(',', fp);
        fprintf(fp, "[%.2f,", st->errors[i].t);
        json_escape(fp, st->errors[i].msg);
        fputc(']', fp);
    }
    fprintf(fp, "],\"shard_path\":");
    json_escape(fp, cfg->shard_path ? cfg->shard_path : "");
    fprintf(fp, ",\"registry_path\":");
    json_escape(fp, cfg->registry_path ? cfg->registry_path : "");
    fprintf(fp, "}");
}

static int run_kn_session(const SleeperConfig *cfg, SleeperState *st_out) {
    SleeperState *st = (SleeperState *)calloc(1, sizeof(SleeperState));
    if (!st) return 1;
    st->fd = -1;
    st->title = (cfg->title && *cfg->title) ? cfg->title : "krunk";
    st->profile_id = cfg->profile_id ? cfg->profile_id : TITLE_PROFILE_KRUNK;
    st->match_id = (cfg->lobby_id && *cfg->lobby_id) ? cfg->lobby_id : "kn-lobby";
    generate_session_nonce(st->session_nonce);

    if (cfg->out_dir && *cfg->out_dir) {
        if (ensure_dir(cfg->out_dir, 0750) != 0) {
            perror("mkdir out-dir");
            free(st);
            return 1;
        }
    }

    if (cfg->shard_path && *cfg->shard_path) {
        int sfd = open(cfg->shard_path, O_CREAT | O_EXCL | O_NOFOLLOW | O_WRONLY, 0640);
        if (sfd < 0) {
            perror("open shard");
            free(st);
            return 1;
        }
        struct stat ssb;
        if (fstat(sfd, &ssb) != 0 || !S_ISREG(ssb.st_mode) || ssb.st_nlink != 1) {
            fprintf(stderr, "error: shard security check failed (regular file with nlink==1 required)\n");
            close(sfd);
            free(st);
            return 1;
        }
        st->shard_fp = fdopen(sfd, "w");
        if (!st->shard_fp) {
            close(sfd);
            free(st);
            return 1;
        }
        fprintf(st->shard_fp,
                "{\"ev\":\"meta\",\"schema_version\":%d,\"schema\":\"c11_sleeper_v2\","
                "\"title\":\"%s\",\"profile_id\":%d,\"session_nonce\":\"%s\",\"host\":",
                SHARD_SCHEMA_VERSION, st->title, st->profile_id, st->session_nonce);
        json_escape(st->shard_fp, cfg->host);
        fprintf(st->shard_fp, ",\"port\":%d,\"lobby_id\":", cfg->port);
        json_escape(st->shard_fp, cfg->lobby_id);
        fprintf(st->shard_fp, ",\"session_id\":");
        json_escape(st->shard_fp, cfg->session_id);
        fprintf(st->shard_fp, ",\"duration_s\":%.2f,\"spectate\":%d}\n", cfg->duration_s, cfg->spectate);
    }

    st->fd = tcp_connect(cfg->host, cfg->port);
    if (st->fd < 0) {
        perror("connect lobby");
        if (st->shard_fp) fclose(st->shard_fp);
        free(st);
        return 1;
    }

    struct timeval tv;
    tv.tv_sec = 0;
    tv.tv_usec = 500000;
    (void)setsockopt(st->fd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));

    st->t0 = now_mono_s();
    if (kn_send_hello_v1(st->fd) != 0 ||
        kn_send_join(st->fd, cfg->name) != 0 ||
        kn_send_ent(st, 0, cfg->spectate) != 0) {
        fprintf(stderr, "error: failed sending initial HELLO/JOIN/ENT\n");
        close(st->fd);
        if (st->shard_fp) fclose(st->shard_fp);
        free(st);
        return 1;
    }

    double end_t = st->t0 + cfg->duration_s;
    while (now_mono_s() < end_t) {
        int rc = kn_pump(st);
        if (rc <= 0) break;

        double now = now_mono_s();
        double dt = now - st->t0;
        if (now - st->last_ping >= 2.0) {
            st->last_ping = now;
            if (kn_send_ping(st->fd, (uint32_t)(dt * 1000.0)) != 0) break;
        }
        if (now - st->last_input >= 0.5) {
            st->last_input = now;
            st->input_seq++;
            if (kn_send_input(st->fd, st->input_seq) != 0) break;
        }
        if (cfg->respawn && !cfg->spectate && st->me_dead &&
            dt - st->me_dead_at >= 3.5 && now - st->last_respawn >= 2.0) {
            st->last_respawn = now;
            if (kn_send_ent(st, 0, 0) != 0) break;
        }
        if (dt - st->last_sample_t >= 1.0) {
            st->last_sample_t = dt;
            int active_idx[MAX_PLAYERS];
            int nact = 0;
            for (int i = 0; i < st->player_count; i++) {
                if (st->players[i].used && st->players[i].active && !st->players[i].is_you) {
                    active_idx[nact++] = i;
                }
            }
            if (nact >= 2) {
                st->clump_samples++;
                int close_cnt = 0;
                for (int i = 0; i < nact; i++) {
                    double best = 1e9;
                    int in20 = 1;
                    for (int j = 0; j < nact; j++) {
                        if (i == j) continue;
                        double d = dist3(st->players[active_idx[i]].pos, st->players[active_idx[j]].pos);
                        if (d < best) best = d;
                        if (d < 20.0) in20++;
                    }
                    if (best < 1e8) {
                        st->min_bot_dist_sum += best;
                        st->min_bot_dist_n++;
                    }
                    if (in20 >= 3) close_cnt++;
                }
                if (close_cnt > 0) st->clump_hit_samples++;
            }
        }
    }

    st->elapsed_s = now_mono_s() - st->t0;
    close(st->fd);
    st->fd = -1;

    if (st->shard_fp) {
        fputs("{\"ev\":\"summary\",\"data\":", st->shard_fp);
        write_summary_json(st->shard_fp, cfg, st);
        fputs("}\n", st->shard_fp);
        fflush(st->shard_fp);
        fclose(st->shard_fp);
        st->shard_fp = NULL;
    }

    int reg_rc = write_registry_0600(cfg, st);
    if (cfg->summary_path && *cfg->summary_path) {
        FILE *sf = fopen(cfg->summary_path, "w");
        if (sf) {
            write_summary_json(sf, cfg, st);
            fputc('\n', sf);
            fclose(sf);
        }
    }
    write_summary_json(stdout, cfg, st);
    fputc('\n', stdout);

    if (st_out) *st_out = *st;
    free(st);
    return reg_rc == 0 ? 0 : 1;
}

/* --- Self-test --- */

static int run_kn_protocol_self_test(void) {
    int lfd = socket(AF_INET, SOCK_STREAM, 0);
    struct sockaddr_in sa;
    memset(&sa, 0, sizeof(sa));
    sa.sin_family = AF_INET;
    sa.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    sa.sin_port = 0;
    if (lfd < 0 || bind(lfd, (struct sockaddr *)&sa, sizeof(sa)) != 0 || listen(lfd, 1) != 0) {
        fprintf(stderr, "FAIL: kn mock bind/listen\n");
        if (lfd >= 0) close(lfd);
        return 1;
    }
    socklen_t sl = sizeof(sa);
    getsockname(lfd, (struct sockaddr *)&sa, &sl);
    int port = ntohs(sa.sin_port);

    pid_t pid = fork();
    if (pid == 0) {
        int cfd = accept(lfd, NULL, NULL);
        if (cfd >= 0) {
            uint8_t sink[1024];
            (void)recv(cfd, sink, sizeof(sink), 0);

            uint8_t p[128];
            /* SPAWN me (uid=1) */
            memset(p, 0, SPAWN_BASE_LEN);
            wr_i32_le(p + 0, 1); p[4] = 1; p[5] = 1; wr_i32_le(p + 6, 0); wr_i32_le(p + 10, 1);
            wr_f32_le(p + 14, 100.0f); wr_i32_le(p + 18, 100);
            wr_cstr(p + 42, 32, "sleeper_test");
            (void)kn_send_pkt(cfd, PKT_SPAWN, p, SPAWN_BASE_LEN);

            /* SPAWN bot 1 (uid=10001, team=2) */
            memset(p, 0, SPAWN_BASE_LEN);
            wr_i32_le(p + 0, 10001); p[4] = 0; p[5] = 1; wr_i32_le(p + 6, 0); wr_i32_le(p + 10, 2);
            wr_f32_le(p + 14, 100.0f); wr_i32_le(p + 18, 100);
            wr_cstr(p + 42, 32, "BotAlpha");
            (void)kn_send_pkt(cfd, PKT_SPAWN, p, SPAWN_BASE_LEN);

            /* SPAWN bot 2 (uid=10002, team=1) */
            memset(p, 0, SPAWN_BASE_LEN);
            wr_i32_le(p + 0, 10002); p[4] = 0; p[5] = 1; wr_i32_le(p + 6, 1); wr_i32_le(p + 10, 1);
            wr_f32_le(p + 14, 100.0f); wr_i32_le(p + 18, 100);
            wr_cstr(p + 42, 32, "BotBeta");
            (void)kn_send_pkt(cfd, PKT_SPAWN, p, SPAWN_BASE_LEN);

            /* PLAYER_INFO */
            memset(p, 0, PINFO_LEN);
            wr_i32_le(p + 0, 10001); wr_i32_le(p + 4, 2000001); wr_i32_le(p + 8, 12);
            (void)kn_send_pkt(cfd, PKT_PLAYER_INFO, p, PINFO_LEN);

            /* STATE move bot 1 */
            memset(p, 0, STATE_V1_LEN);
            wr_i32_le(p + 0, 10001); p[8] = 1; wr_f32_le(p + 13, 25.0f);
            (void)kn_send_pkt(cfd, PKT_STATE, p, STATE_V1_LEN);

            /* STATE with non-finite float (must be dropped and increment dropped_samples) */
            memset(p, 0, STATE_V1_LEN);
            wr_i32_le(p + 0, 10001); p[8] = 1; wr_f32_le(p + 13, NAN);
            (void)kn_send_pkt(cfd, PKT_STATE, p, STATE_V1_LEN);

            /* SHOT (first=1) from bot 1 */
            memset(p, 0, SHOT_LEN);
            wr_i32_le(p + 0, 10001); wr_i32_le(p + 4, 2); p[30] = 1;
            (void)kn_send_pkt(cfd, PKT_SHOT, p, SHOT_LEN);

            /* HIT */
            memset(p, 0, 4);
            (void)kn_send_pkt(cfd, PKT_HIT, p, 4);

            /* HEALTH dmg on bot 2 */
            memset(p, 0, HEALTH_LEN);
            wr_i32_le(p + 0, 10002); wr_f32_le(p + 4, 65.0f); p[8] = 1;
            (void)kn_send_pkt(cfd, PKT_HEALTH, p, HEALTH_LEN);

            /* KILL bot 2 by bot 1 (enemy kill, hs=1, wb=0) */
            memset(p, 0, KILL_LEN);
            wr_i32_le(p + 0, 10002); wr_i32_le(p + 4, 10001); wr_i32_le(p + 8, 2); p[12] = 1; p[13] = 0;
            (void)kn_send_pkt(cfd, PKT_KILL, p, KILL_LEN);

            /* TIMER + END + LEAVE */
            memset(p, 0, TIMER_LEN);
            wr_i32_le(p + 0, 180); p[4] = 0;
            (void)kn_send_pkt(cfd, PKT_TIMER, p, TIMER_LEN);
            (void)kn_send_pkt(cfd, PKT_END, NULL, 0);
            /* LEAVE */
            memset(p, 0, LEAVE_LEN);
            wr_i32_le(p + 0, 10002);
            (void)kn_send_pkt(cfd, PKT_LEAVE, p, LEAVE_LEN);
            (void)shutdown(cfd, SHUT_WR);
            while (recv(cfd, sink, sizeof(sink), 0) > 0) {}
            close(cfd);
        }
        close(lfd);
        _exit(0);
    }

    char reg_path[] = "/tmp/kn_sleeper_selftest_reg_XXXXXX";
    int rfd = mkstemp(reg_path);
    if (rfd < 0) {
        close(lfd);
        return 1;
    }
    close(rfd);
    unlink(reg_path);

    char shard_path[] = "/tmp/kn_sleeper_selftest_shard_XXXXXX";
    int shfd = mkstemp(shard_path);
    if (shfd < 0) {
        close(lfd);
        return 1;
    }
    close(shfd);
    unlink(shard_path);

    SleeperConfig cfg;
    memset(&cfg, 0, sizeof(cfg));
    cfg.host = "127.0.0.1";
    cfg.port = port;
    cfg.title = "krunk";
    cfg.profile_id = TITLE_PROFILE_KRUNK;
    cfg.lobby_id = "selftest";
    cfg.name = "sleeper_test";
    cfg.duration_s = 1.0;
    cfg.respawn = 1;
    cfg.shard_path = shard_path;
    cfg.registry_path = reg_path;
    snprintf(cfg.session_id, sizeof(cfg.session_id), "selftest-1");

    SleeperState st;
    memset(&st, 0, sizeof(st));
    int rc = run_kn_session(&cfg, &st);
    int wstatus = 0;
    waitpid(pid, &wstatus, 0);
    close(lfd);

    struct stat sb, shsb;
    int perms_ok = (stat(reg_path, &sb) == 0 && (sb.st_mode & 0777) == 0600);
    int shard_ok = (stat(shard_path, &shsb) == 0 && (shsb.st_mode & 0777) == 0640);
    char shard_buf[8192];
    size_t shard_n = 0;
    if (shard_ok) {
        FILE *sfp = fopen(shard_path, "r");
        if (sfp) {
            shard_n = fread(shard_buf, 1, sizeof(shard_buf) - 1, sfp);
            shard_buf[shard_n] = '\0';
            fclose(sfp);
        }
    }
    unlink(reg_path);
    unlink(shard_path);

    int schema_ok = shard_ok &&
        strstr(shard_buf, "\"schema_version\":2") != NULL &&
        strstr(shard_buf, "\"title\":\"krunk\"") != NULL &&
        strstr(shard_buf, "\"profile_id\":1") != NULL &&
        strstr(shard_buf, "\"player_id\":10001") != NULL &&
        strstr(shard_buf, "\"input_seq\":1") != NULL &&
        strstr(shard_buf, "\"human_proof\":") != NULL &&
        strstr(shard_buf, "\"session_nonce\":") != NULL &&
        strstr(shard_buf, "nan") == NULL;

    if (rc != 0 || !perms_ok || !schema_ok || st.dropped_samples != 1 ||
        st.kills_total != 1 || st.bot_kills != 1 ||
        st.wallbangs != 0 || st.team_kills != 0 || st.headshots != 1 ||
        st.bot_shots_first != 1 || st.bot_shot_rays != 1 || st.pkt_hit_events != 1 ||
        st.hit_events_total != 1 || fabs(st.damage_total - 35.0) > 0.1 ||
        st.end_events != 1 || st.bot_leaves != 1 || !st.has_timer) {
        fprintf(stderr, "FAIL: kn protocol self-test mismatch (rc=%d perms=%d schema=%d dropped=%llu kills=%d shots=%d dmg=%.1f)\n",
                rc, perms_ok, schema_ok, (unsigned long long)st.dropped_samples,
                st.kills_total, st.bot_shots_first, st.damage_total);
        return 1;
    }
    return 0;
}

static int run_self_test(void) {
    char req[1024];
    int n = build_connect_req(req, sizeof(req), "127.0.0.1", 21015);
    if (n <= 0 || !strstr(req, "CONNECT 127.0.0.1:21015 HTTP/1.1\r\n")) {
        fprintf(stderr, "FAIL: CONNECT req framing\n");
        return 1;
    }
    n = build_ws_upgrade_req(req, sizeof(req), "rust.krunk.io", 443, "/ws", "https://rust.krunk.io", "203.0.113.42");
    if (n <= 0 || !strstr(req, "X-Forwarded-For: 203.0.113.42\r\n") || !strstr(req, "Upgrade: websocket\r\n")) {
        fprintf(stderr, "FAIL: WS upgrade req framing\n");
        return 1;
    }
    if (build_ws_upgrade_req(req, sizeof(req), "rust.krunk.io", 443, "/ws", "https://rust.krunk.io", "1.2.3.4\r\nBad: 1") >= 0) {
        fprintf(stderr, "FAIL: CRLF injection was not rejected\n");
        return 1;
    }

    char ph[128], pp[128];
    int pport = 0;
    if (parse_host_port(DEFAULT_PROXY_URL, ph, sizeof(ph), &pport, pp, sizeof(pp)) != 0 ||
        strcmp(ph, "127.0.0.1") != 0 || pport != 51680) {
        fprintf(stderr, "FAIL: default proxy parse (%s:%d)\n", ph, pport);
        return 1;
    }

    /* Loopback mock HTTP CONNECT proxy test on an ephemeral port (never touches 51680). */
    int lfd = socket(AF_INET, SOCK_STREAM, 0);
    struct sockaddr_in sa;
    memset(&sa, 0, sizeof(sa));
    sa.sin_family = AF_INET;
    sa.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    sa.sin_port = 0;
    if (lfd < 0 || bind(lfd, (struct sockaddr *)&sa, sizeof(sa)) != 0 || listen(lfd, 1) != 0) {
        fprintf(stderr, "FAIL: loopback bind/listen\n");
        return 1;
    }
    socklen_t sl = sizeof(sa);
    getsockname(lfd, (struct sockaddr *)&sa, &sl);
    int mock_port = ntohs(sa.sin_port);

    pid_t pid = fork();
    if (pid == 0) {
        int cfd = accept(lfd, NULL, NULL);
        char buf[1024];
        if (cfd >= 0 && recv_until_hdr_end(cfd, buf, sizeof(buf)) > 0) {
            const char *ok = "HTTP/1.1 200 Connection Established\r\n\r\n";
            (void)send_all(cfd, ok, strlen(ok));
            if (recv_until_hdr_end(cfd, buf, sizeof(buf)) > 0 && strstr(buf, "X-Forwarded-For: 198.51.100.7\r\n")) {
                const char *sw = "HTTP/1.1 101 Switching Protocols\r\n\r\n";
                (void)send_all(cfd, sw, strlen(sw));
            }
            close(cfd);
        }
        close(lfd);
        _exit(0);
    }

    int fd = tcp_connect("127.0.0.1", mock_port);
    if (fd < 0) { fprintf(stderr, "FAIL: connect mock proxy\n"); return 1; }
    char resp[2048];
    build_connect_req(req, sizeof(req), "127.0.0.1", 21015);
    if (send_all(fd, req, strlen(req)) != 0 || recv_until_hdr_end(fd, resp, sizeof(resp)) <= 0 || !strstr(resp, " 200 ")) {
        fprintf(stderr, "FAIL: CONNECT handshake\n");
        close(fd); close(lfd);
        return 1;
    }
    build_ws_upgrade_req(req, sizeof(req), "127.0.0.1", 21015, "/ws", "https://rust.krunk.io", "198.51.100.7");
    if (send_all(fd, req, strlen(req)) != 0 || recv_until_hdr_end(fd, resp, sizeof(resp)) <= 0 || !strstr(resp, " 101 ")) {
        fprintf(stderr, "FAIL: WS upgrade through CONNECT proxy\n");
        close(fd); close(lfd);
        return 1;
    }
    close(fd);
    close(lfd);
    int wstatus = 0;
    waitpid(pid, &wstatus, 0);

    int pid_krunk = 0, pid_krunker = 0;
    const char *c_krunk = NULL, *c_krunker = NULL;
    if (parse_title_arg("krunk", &pid_krunk, &c_krunk) != 0 || pid_krunk != TITLE_PROFILE_KRUNK || strcmp(c_krunk, "krunk") != 0 ||
        parse_title_arg("krunker", &pid_krunker, &c_krunker) != 0 || pid_krunker != TITLE_PROFILE_KRUNKER || strcmp(c_krunker, "krunker") != 0 ||
        parse_title_arg("bogus", NULL, NULL) == 0) {
        fprintf(stderr, "FAIL: --title selector parsing\n");
        return 1;
    }

    if (run_kn_protocol_self_test() != 0) return 1;

    printf("PASS: kn_sleeper self-test (default_proxy=%s, title={krunk,krunker}, v2_shard_schema, CONNECT tunnel, XFF, CRLF reject, KN binary opcodes, 0600 registry)\n", DEFAULT_PROXY_URL);
    return 0;
}

int main(int argc, char **argv) {
    const char *ws_url = NULL;
    const char *proxy_url = DEFAULT_PROXY_URL;
    const char *origin = NULL;
    const char *title = "krunk";
    int profile_id = TITLE_PROFILE_KRUNK;
    const char *xff = NULL;
    const char *host = NULL;
    int port = 0;
    double duration_s = 45.0;
    const char *name = "sleeper_c11";
    const char *lobby_id = NULL;
    const char *out_dir = NULL;
    const char *registry_path = NULL;
    const char *summary_path = NULL;
    int spectate = 0;
    int respawn = 1;
    int self_test = 0;

    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "--self-test") == 0) self_test = 1;
        else if (strcmp(argv[i], "--title") == 0 && i + 1 < argc) {
            if (parse_title_arg(argv[++i], &profile_id, &title) != 0) {
                fprintf(stderr, "error: --title must be 'krunk' or 'krunker'\n");
                return 1;
            }
        }
        else if (strcmp(argv[i], "--url") == 0 && i + 1 < argc) ws_url = argv[++i];
        else if (strcmp(argv[i], "--proxy") == 0 && i + 1 < argc) proxy_url = argv[++i];
        else if (strcmp(argv[i], "--origin") == 0 && i + 1 < argc) origin = argv[++i];
        else if (strcmp(argv[i], "--xff") == 0 && i + 1 < argc) xff = argv[++i];
        else if (strcmp(argv[i], "--host") == 0 && i + 1 < argc) host = argv[++i];
        else if (strcmp(argv[i], "--port") == 0 && i + 1 < argc) port = atoi(argv[++i]);
        else if (strcmp(argv[i], "--duration") == 0 && i + 1 < argc) duration_s = atof(argv[++i]);
        else if (strcmp(argv[i], "--name") == 0 && i + 1 < argc) name = argv[++i];
        else if (strcmp(argv[i], "--lobby-id") == 0 && i + 1 < argc) lobby_id = argv[++i];
        else if (strcmp(argv[i], "--out-dir") == 0 && i + 1 < argc) out_dir = argv[++i];
        else if (strcmp(argv[i], "--registry") == 0 && i + 1 < argc) registry_path = argv[++i];
        else if (strcmp(argv[i], "--summary-out") == 0 && i + 1 < argc) summary_path = argv[++i];
        else if (strcmp(argv[i], "--spectate") == 0) spectate = 1;
        else if (strcmp(argv[i], "--no-respawn") == 0) respawn = 0;
        else {
            fprintf(stderr,
                    "usage: %s [--self-test]\n"
                    "       %s --host IP --port PORT [--title krunk|krunker] [--duration S] [--name N] [--lobby-id ID]\n"
                    "          [--out-dir DIR] [--registry FILE] [--summary-out FILE] [--spectate] [--no-respawn]\n"
                    "       %s --url ws://... [--title krunk|krunker] [--proxy http://127.0.0.1:51680] [--xff IP] [--origin URL]\n",
                    argv[0], argv[0], argv[0]);
            return 1;
        }
    }
    if (!origin) {
        origin = (profile_id == TITLE_PROFILE_KRUNKER) ? "https://krunker.io" : "https://rust.krunk.io";
    }
    if (self_test) return run_self_test();

    /* Direct KrunkNative binary lobby mode */
    if (host && port > 0) {
        SleeperConfig cfg;
        memset(&cfg, 0, sizeof(cfg));
        char auto_lobby[64], shard_buf[1024], reg_buf[1024], sum_buf[1024];
        long long ts = (long long)time(NULL);

        cfg.host = host;
        cfg.port = port;
        cfg.title = title;
        cfg.profile_id = profile_id;
        cfg.duration_s = (duration_s > 0.0) ? duration_s : 45.0;
        cfg.name = name;
        if (!lobby_id || !*lobby_id) {
            snprintf(auto_lobby, sizeof(auto_lobby), "kn-lobby-%d", port);
            cfg.lobby_id = auto_lobby;
        } else {
            cfg.lobby_id = lobby_id;
        }
        cfg.spectate = spectate;
        cfg.respawn = respawn;
        cfg.out_dir = out_dir;
        snprintf(cfg.session_id, sizeof(cfg.session_id), "c11-%s-%d-%lld", title, port, ts);

        if (out_dir && *out_dir) {
            snprintf(shard_buf, sizeof(shard_buf), "%s/sleeper_c11_%s_%d_%lld.jsonl", out_dir, title, port, ts);
            cfg.shard_path = shard_buf;
            if (!registry_path) {
                snprintf(reg_buf, sizeof(reg_buf), "%s/peer_bot_registry.json", out_dir);
                cfg.registry_path = reg_buf;
            } else {
                cfg.registry_path = registry_path;
            }
            if (!summary_path) {
                snprintf(sum_buf, sizeof(sum_buf), "%s/summary_%d.json", out_dir, port);
                cfg.summary_path = sum_buf;
            } else {
                cfg.summary_path = summary_path;
            }
        } else {
            cfg.registry_path = registry_path;
            cfg.summary_path = summary_path;
        }
        return run_kn_session(&cfg, NULL);
    }

    if (!ws_url) {
        fprintf(stderr, "error: --host/--port, --url, or --self-test required\n");
        return 1;
    }
    if (has_crlf(xff) || has_crlf(origin)) {
        fprintf(stderr, "error: CRLF not allowed in headers\n");
        return 1;
    }

    char dhost[256], dpath[512];
    int dport = 0;
    if (parse_host_port(ws_url, dhost, sizeof(dhost), &dport, dpath, sizeof(dpath)) != 0) {
        fprintf(stderr, "error: bad --url %s\n", ws_url);
        return 1;
    }

    int fd = -1;
    char req[2048], resp[4096];
    if (proxy_url && *proxy_url) {
        char phost[256], ppath[128];
        int pport = 0;
        if (parse_host_port(proxy_url, phost, sizeof(phost), &pport, ppath, sizeof(ppath)) != 0) {
            fprintf(stderr, "error: bad --proxy %s\n", proxy_url);
            return 1;
        }
        fd = tcp_connect(phost, pport);
        if (fd < 0) { perror("proxy connect"); return 1; }
        int n = build_connect_req(req, sizeof(req), dhost, dport);
        if (n < 0 || send_all(fd, req, (size_t)n) != 0 ||
            recv_until_hdr_end(fd, resp, sizeof(resp)) <= 0 || !strstr(resp, " 200 ")) {
            fprintf(stderr, "error: proxy CONNECT failed for %s:%d via %s\n", dhost, dport, proxy_url);
            close(fd);
            return 1;
        }
    } else {
        fd = tcp_connect(dhost, dport);
        if (fd < 0) { perror("connect"); return 1; }
    }

    int n = build_ws_upgrade_req(req, sizeof(req), dhost, dport, dpath, origin, xff);
    if (n < 0 || send_all(fd, req, (size_t)n) != 0 || recv_until_hdr_end(fd, resp, sizeof(resp)) <= 0) {
        fprintf(stderr, "error: WebSocket upgrade failed\n");
        close(fd);
        return 1;
    }
    if (!strstr(resp, " 101 ")) {
        char *eol = strstr(resp, "\r\n");
        if (eol) *eol = '\0';
        fprintf(stderr, "error: upgrade rejected: %s\n", resp);
        close(fd);
        return 1;
    }
    printf("CONNECTED url=%s proxy=%s xff=%s\n", ws_url, (proxy_url && *proxy_url) ? proxy_url : "direct", xff ? xff : "none");
    close(fd);
    return 0;
}
