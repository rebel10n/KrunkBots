/* Pure-C11 krunker.io telemetry client for KrunkBots (zero Python deps).
 *
 * Speaks the REAL krunker.io wire protocol end to end:
 *   - HTTP/1.1 + RFC 6455 WebSocket upgrade (client-masked binary frames)
 *   - MessagePack framing (hand-rolled encoder/decoder, no deps)
 *   - C2S frames carry the mandatory 2-byte `ahNum` trailer (nibble pair)
 *   - S2C frames carry a 2-byte trailing pad stripped before MessagePack decode
 *   - Join sequence: io-init -> load -> init -> en -> q (input window) -> po (heartbeat)
 *
 * Transport: direct TCP/TLS, or through an HTTP CONNECT proxy (the edge CONNECT
 * proxy on edge). CONNECT is used for plain ws:// targets and CONNECT+TLS for
 * wss:// targets.
 *
 * Output: shared-core v2 JSONL telemetry shards, one record per sample, under
 * the shard directory given by --out-dir.
 *
 * Build: cc -std=c11 -O3 -Wall -Wextra -Werror -o kn_krunker kn_krunker.c -lssl -lcrypto -lm
 */
#define _POSIX_C_SOURCE 200809L
#include <arpa/inet.h>
#include <errno.h>
#include <fcntl.h>
#include <math.h>
#include <netdb.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <poll.h>
#include <signal.h>
#include <stdarg.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <strings.h>
#include <ctype.h>
#include <dirent.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/time.h>
#include <sys/un.h>
#include <time.h>
#include <unistd.h>

/* The policy peer struct is only needed when c/kn_policy.h is present. */
#if defined(__has_include)
#if __has_include("kn_policy.h")
#include "kn_policy.h"
#define KN_HAVE_POLICY_HDR 1
#endif
#endif

#include <openssl/err.h>
#include <openssl/ssl.h>
#include <openssl/x509v3.h>

#define SHARD_SCHEMA_VERSION 2

/* Input window cadence. The shipped client pumps its input at about 60 Hz
 * (IDA 0x7bfb60 line 1026, "> 16.0" ms per pump). Our old 20 Hz window was
 * three times slower than the server expects, and a lobby that does not see
 * an input window can time out the connection. */
#define INPUT_INTERVAL_S (1.0 / 60.0)

/* The dt carried in the input window, in milliseconds. It has to match the
 * input cadence, otherwise the server's own tick accounting drifts against
 * the client's. */
#define INPUT_DT_MS (1000.0 / 60.0)
/* Per-segment rollover cap (16 MiB). When reached, the writer closes the
 * current segment and opens <base>_part0001.jsonl, <base>_part0002.jsonl, etc.
 * ASCII '.' (46) sorts before '_' (95), so flat *.jsonl globs keep segment 0
 * before _part0001.._part9999 in write order. */
#define SHARD_SEGMENT_MAX_BYTES (16u * 1024u * 1024u)
/* Total per-session byte cap (512 MiB). Measured worst case on edge
 * (2026-12-26) was ~188 KB/s (~112 MB for a 600 s session at 60 Hz with 8
 * peers), so 512 MiB gives >4x headroom while bounding runaway disk use. If
 * reached, the session exits with end_reason="shard_total_limit_reached". */
#define SHARD_MAX_TOTAL_SESSION_BYTES (512u * 1024u * 1024u)
#define SHARD_MAX_SEGMENTS 9999u
#define SHARD_MAX_SESSION_BYTES SHARD_SEGMENT_MAX_BYTES
#define TITLE_PROFILE_KRUNK 1
#define TITLE_PROFILE_KRUNKER 2

#define WS_MAX_FRAME (4u * 1024u * 1024u)
#define MP_MAX_DEPTH 16

#define ADD_PLAYERS_STRIDE 53
#define UPDATE_PLAYERS_STRIDE 13
#define SYNC_PLAYER_MIN_FIELDS 26

#define AHNUM_STEP 0x02

/* The public lobby is selected by the REGION, not by the egress IP. When
 * the server cuts a session short, the fix is to resolve a DIFFERENT lobby,
 * which means asking the matchmaker for a different region. Without this a
 * bot that re-picks its egress but keeps its region gets handed the exact
 * same lobby again and is cut in exactly the same way.
 *
 * The list holds only regions the matchmaker answers without a challenge
 * token. Measured live on 2026-12-26, same egress and same account for
 * every region: us-nj, us-tx, au-syd, sgp, jb-hnd, de-fra and brz answer
 * 400 {"error":"CaptchaRequired"}, while us-ca-sv, eu-fra, us-ca-lax,
 * au-mel and uk-lon answer 200. A gated region burns a captcha attempt on
 * every seek, so rotating into one is worse than staying put. */
static const char *const KR_REGION_ROTATION[] = {
    "us-ca-sv", "eu-fra", "us-ca-lax", "au-mel", "uk-lon",
};
#define KR_REGION_ROTATION_N     ((int)(sizeof(KR_REGION_ROTATION) / sizeof(KR_REGION_ROTATION[0])))

static const char *rotate_region(char *region, size_t region_cap) {
    int cur = -1;
    for (int i = 0; i < KR_REGION_ROTATION_N; i++) {
        if (strcmp(region, KR_REGION_ROTATION[i]) == 0) {
            cur = i;
            break;
        }
    }
    int next = (cur < 0) ? 0 : (cur + 1) % KR_REGION_ROTATION_N;
    snprintf(region, region_cap, "%s", KR_REGION_ROTATION[next]);
    return KR_REGION_ROTATION[next];
}
#define AHNUM_EXEMPT_WIRE "cptR"

#define MAX_PEERS 64
#define MAX_ERRORS 32

/* ------------------------------------------------------------------ */
/* Small utilities                                                     */
/* ------------------------------------------------------------------ */

static double now_monotonic(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec / 1e9;
}

static int64_t now_wall_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_REALTIME, &ts);
    return (int64_t)ts.tv_sec * 1000 + ts.tv_nsec / 1000000;
}

static void log_msg(const char *fmt, ...) {
    va_list ap;
    va_start(ap, fmt);
    fprintf(stderr, "[kn_krunker] ");
    vfprintf(stderr, fmt, ap);
    fprintf(stderr, "\n");
    va_end(ap);
    fflush(stderr);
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
        struct timeval tv;
        gettimeofday(&tv, NULL);
        uint64_t mix = (uint64_t)tv.tv_sec * 1000000u + (uint64_t)tv.tv_usec;
        mix ^= (uint64_t)(uintptr_t)&raw;
        for (size_t i = 0; i < sizeof(raw); i++) {
            raw[i] = (uint8_t)((mix >> (i % 8 * 8)) ^ (i * 37u));
        }
    }
    static const char *hexd = "0123456789abcdef";
    for (size_t i = 0; i < sizeof(raw); i++) {
        out_hex[i * 2] = hexd[raw[i] >> 4];
        out_hex[i * 2 + 1] = hexd[raw[i] & 0x0f];
    }
    out_hex[32] = '\0';
}

static void urandom_bytes(uint8_t *out, size_t n) {
    int ufd = open("/dev/urandom", O_RDONLY);
    if (ufd >= 0) {
        ssize_t r = read(ufd, out, n);
        close(ufd);
        if (r == (ssize_t)n) return;
    }
    for (size_t i = 0; i < n; i++) out[i] = (uint8_t)(rand() & 0xff);
}

/* Fast per-process xorshift64* PRNG seeded once from /dev/urandom for RFC 6455
 * client masking keys (avoids 3 open/read/close syscalls per 60 Hz WS frame). */
static void ws_mask_next4(uint8_t out[4]) {
    static uint64_t s_state = 0;
    if (s_state == 0) {
        uint64_t seed = 0;
        urandom_bytes((uint8_t *)&seed, sizeof(seed));
        struct timespec ts;
        clock_gettime(CLOCK_MONOTONIC, &ts);
        seed ^= ((uint64_t)getpid() << 32) ^ (uint64_t)ts.tv_nsec ^ ((uint64_t)ts.tv_sec << 17);
        s_state = seed ? seed : 0x9e3779b97f4a7c15ULL;
    }
    uint64_t x = s_state;
    x ^= x >> 12;
    x ^= x << 25;
    x ^= x >> 27;
    s_state = x;
    uint32_t v = (uint32_t)((x * 0x2545F4914F6CDD1DULL) >> 32);
    out[0] = (uint8_t)(v & 0xff);
    out[1] = (uint8_t)((v >> 8) & 0xff);
    out[2] = (uint8_t)((v >> 16) & 0xff);
    out[3] = (uint8_t)((v >> 24) & 0xff);
}

/* ------------------------------------------------------------------ */
/* MessagePack encoder                                                 */
/* ------------------------------------------------------------------ */

typedef enum {
    MP_NIL,
    MP_BOOL,
    MP_UINT,
    MP_INT,
    MP_F64,
    MP_STR,
    MP_BIN,
    MP_ARRAY,
    MP_MAP
} MpKind;

typedef struct {
    MpKind kind;
    union {
        int b;
        uint64_t u;
        int64_t i;
        double f;
        struct {
            const char *p;
            size_t len;
        } s;
        struct {
            size_t count;
            size_t stride;
            const uint8_t *items;
        } bin;
        struct {
            size_t count;
            size_t stride;
            const uint8_t *items;
        } arr;
    } v;
} MpValue;

typedef struct {
    uint8_t *buf;
    size_t len;
    size_t cap;
    int failed;
} MpBuf;

static void mp_buf_init(MpBuf *b, size_t cap) {
    b->buf = (uint8_t *)malloc(cap);
    b->len = 0;
    b->cap = b->buf ? cap : 0;
    b->failed = b->buf ? 0 : 1;
}

static void mp_buf_free(MpBuf *b) {
    free(b->buf);
    b->buf = NULL;
    b->len = b->cap = 0;
}

static void mp_put(MpBuf *b, const void *data, size_t n) {
    if (b->failed) return;
    if (b->len + n > b->cap) {
        size_t ncap = b->cap ? b->cap : 64;
        while (ncap < b->len + n) ncap *= 2;
        uint8_t *nb = (uint8_t *)realloc(b->buf, ncap);
        if (!nb) {
            b->failed = 1;
            return;
        }
        b->buf = nb;
        b->cap = ncap;
    }
    memcpy(b->buf + b->len, data, n);
    b->len += n;
}

static void mp_put_u8(MpBuf *b, uint8_t v) { mp_put(b, &v, 1); }

static void mp_put_be16(MpBuf *b, uint16_t v) {
    uint8_t t[2] = {(uint8_t)(v >> 8), (uint8_t)(v & 0xff)};
    mp_put(b, t, 2);
}

static void mp_put_be32(MpBuf *b, uint32_t v) {
    uint8_t t[4] = {(uint8_t)(v >> 24), (uint8_t)(v >> 16), (uint8_t)(v >> 8), (uint8_t)(v & 0xff)};
    mp_put(b, t, 4);
}

static void mp_put_be64(MpBuf *b, uint64_t v) {
    uint8_t t[8];
    for (int i = 0; i < 8; i++) t[i] = (uint8_t)(v >> (56 - i * 8));
    mp_put(b, t, 8);
}

static void mp_encode_value(MpBuf *b, const MpValue *v) {
    if (b->failed) return;
    switch (v->kind) {
        case MP_NIL:
            mp_put_u8(b, 0xc0);
            break;
        case MP_BOOL:
            mp_put_u8(b, v->v.b ? 0xc3 : 0xc2);
            break;
        case MP_UINT: {
            uint64_t u = v->v.u;
            if (u <= 0x7f) {
                mp_put_u8(b, (uint8_t)u);
            } else if (u <= 0xff) {
                mp_put_u8(b, 0xcc);
                mp_put_u8(b, (uint8_t)u);
            } else if (u <= 0xffff) {
                mp_put_u8(b, 0xcd);
                mp_put_be16(b, (uint16_t)u);
            } else if (u <= 0xffffffffu) {
                mp_put_u8(b, 0xce);
                mp_put_be32(b, (uint32_t)u);
            } else {
                mp_put_u8(b, 0xcf);
                mp_put_be64(b, u);
            }
            break;
        }
        case MP_INT: {
            int64_t i = v->v.i;
            if (i >= 0) {
                MpValue u;
                u.kind = MP_UINT;
                u.v.u = (uint64_t)i;
                mp_encode_value(b, &u);
            } else if (i >= -32) {
                mp_put_u8(b, (uint8_t)(0xe0 | (i + 32)));
            } else if (i >= -128) {
                mp_put_u8(b, 0xd0);
                mp_put_u8(b, (uint8_t)(int8_t)i);
            } else if (i >= -32768) {
                mp_put_u8(b, 0xd1);
                mp_put_be16(b, (uint16_t)(int16_t)i);
            } else if (i >= -2147483647LL - 1) {
                mp_put_u8(b, 0xd2);
                mp_put_be32(b, (uint32_t)(int32_t)i);
            } else {
                mp_put_u8(b, 0xd3);
                mp_put_be64(b, (uint64_t)i);
            }
            break;
        }
        case MP_F64: {
            double f = v->v.f;
            uint64_t bits;
            memcpy(&bits, &f, 8);
            mp_put_u8(b, 0xcb);
            mp_put_be64(b, bits);
            break;
        }
        case MP_STR: {
            size_t n = v->v.s.len;
            if (n <= 31) {
                mp_put_u8(b, (uint8_t)(0xa0 | n));
            } else if (n <= 0xff) {
                mp_put_u8(b, 0xd9);
                mp_put_u8(b, (uint8_t)n);
            } else if (n <= 0xffff) {
                mp_put_u8(b, 0xda);
                mp_put_be16(b, (uint16_t)n);
            } else {
                mp_put_u8(b, 0xdb);
                mp_put_be32(b, (uint32_t)n);
            }
            mp_put(b, v->v.s.p, n);
            break;
        }
        case MP_BIN: {
            size_t n = v->v.bin.count;
            if (n <= 0xff) {
                mp_put_u8(b, 0xc4);
                mp_put_u8(b, (uint8_t)n);
            } else if (n <= 0xffff) {
                mp_put_u8(b, 0xc5);
                mp_put_be16(b, (uint16_t)n);
            } else {
                mp_put_u8(b, 0xc6);
                mp_put_be32(b, (uint32_t)n);
            }
            mp_put(b, v->v.bin.items, n);
            break;
        }
        case MP_ARRAY: {
            size_t n = v->v.arr.count;
            if (n <= 15) {
                mp_put_u8(b, (uint8_t)(0x90 | n));
            } else if (n <= 0xffff) {
                mp_put_u8(b, 0xdc);
                mp_put_be16(b, (uint16_t)n);
            } else {
                mp_put_u8(b, 0xdd);
                mp_put_be32(b, (uint32_t)n);
            }
            for (size_t i = 0; i < n; i++) {
                MpValue item;
                memcpy(&item, v->v.arr.items + i * v->v.arr.stride, sizeof(MpValue));
                mp_encode_value(b, &item);
            }
            break;
        }
        case MP_MAP: {
            size_t n = v->v.arr.count;
            if (n <= 15) {
                mp_put_u8(b, (uint8_t)(0x80 | n));
            } else if (n <= 0xffff) {
                mp_put_u8(b, 0xde);
                mp_put_be16(b, (uint16_t)n);
            } else {
                mp_put_u8(b, 0xdf);
                mp_put_be32(b, (uint32_t)n);
            }
            for (size_t i = 0; i < n; i++) {
                MpValue key, val;
                memcpy(&key, v->v.arr.items + (2 * i) * v->v.arr.stride, sizeof(MpValue));
                memcpy(&val, v->v.arr.items + (2 * i + 1) * v->v.arr.stride, sizeof(MpValue));
                mp_encode_value(b, &key);
                mp_encode_value(b, &val);
            }
            break;
        }
    }
}

/* ------------------------------------------------------------------ */
/* MessagePack decoder                                                 */
/* ------------------------------------------------------------------ */

/* Tree-based decoder. Every value becomes a node in a flat arena; arrays and
 * maps store their children in a SEPARATE link table so that a node's children
 * stay contiguous even when a child itself has children (the arena is filled
 * depth-first, so child nodes are NOT contiguous inside the node arena). */
typedef enum {
    MPV_NIL,
    MPV_BOOL,
    MPV_INT,
    MPV_UINT,
    MPV_F64,
    MPV_STR,
    MPV_BIN,
    MPV_ARRAY,
    MPV_MAP
} MpValKind;

typedef struct MpNode {
    MpValKind kind;
    union {
        int b;
        int64_t i;
        uint64_t u;
        double f;
        struct {
            const uint8_t *p;
            size_t len;
        } s;
    } v;
    size_t count;    /* array elements, or map pairs */
    size_t link_at;  /* offset into the link table */
} MpNode;

typedef struct {
    MpNode *nodes;
    size_t node_count;
    size_t node_cap;
    size_t *links;
    size_t link_count;
    size_t link_cap;
    int err;
} MpTree;

typedef struct {
    const uint8_t *data;
    size_t len;
    size_t pos;
} MpRd;

static int mp_rd_bytes(MpRd *r, size_t n, const uint8_t **out) {
    if (n > r->len - r->pos) return -1;
    *out = r->data + r->pos;
    r->pos += n;
    return 0;
}

static uint64_t mp_read_be_n(MpTree *t, MpRd *r, int nbytes) {
    const uint8_t *p;
    uint64_t v = 0;
    if (mp_rd_bytes(r, (size_t)nbytes, &p) != 0) {
        t->err = 1;
        return 0;
    }
    for (int i = 0; i < nbytes; i++) v = (v << 8) | p[i];
    return v;
}

static void mp_tree_free(MpTree *t) {
    free(t->nodes);
    free(t->links);
    t->nodes = NULL;
    t->links = NULL;
    t->node_count = t->node_cap = 0;
    t->link_count = t->link_cap = 0;
}

static int mp_tree_grow_nodes(MpTree *t) {
    if (t->node_count < t->node_cap) return 0;
    size_t ncap = t->node_cap ? t->node_cap * 2 : 64;
    MpNode *nn = (MpNode *)realloc(t->nodes, ncap * sizeof(MpNode));
    if (!nn) return -1;
    t->nodes = nn;
    t->node_cap = ncap;
    return 0;
}

static int mp_tree_grow_links(MpTree *t, size_t extra) {
    if (t->link_count + extra <= t->link_cap) return 0;
    size_t ncap = t->link_cap ? t->link_cap : 128;
    while (ncap < t->link_count + extra) ncap *= 2;
    size_t *nl = (size_t *)realloc(t->links, ncap * sizeof(size_t));
    if (!nl) return -1;
    t->links = nl;
    t->link_cap = ncap;
    return 0;
}

static size_t mp_tree_read(MpTree *t, MpRd *r, int depth) {
    if (t->err) return 0;
    if (depth > MP_MAX_DEPTH) {
        t->err = 1;
        return 0;
    }
    if (mp_tree_grow_nodes(t) != 0) {
        t->err = 1;
        return 0;
    }
    size_t idx = t->node_count++;
    memset(&t->nodes[idx], 0, sizeof(t->nodes[idx]));
    const uint8_t *p;
    if (mp_rd_bytes(r, 1, &p) != 0) {
        t->err = 1;
        return idx;
    }
    uint8_t tag = p[0];
    if (tag <= 0x7f) {
        t->nodes[idx].kind = MPV_UINT;
        t->nodes[idx].v.u = tag;
        return idx;
    }
    if (tag >= 0xe0) {
        t->nodes[idx].kind = MPV_INT;
        t->nodes[idx].v.i = (int8_t)tag;
        return idx;
    }
    if ((tag & 0xf0) == 0x80) {
        t->nodes[idx].kind = MPV_MAP;
        t->nodes[idx].count = (size_t)(tag & 0x0f);
        goto read_children;
    }
    if ((tag & 0xf0) == 0x90) {
        t->nodes[idx].kind = MPV_ARRAY;
        t->nodes[idx].count = (size_t)(tag & 0x0f);
        goto read_children;
    }
    if ((tag & 0xe0) == 0xa0) {
        size_t sl = (size_t)(tag & 0x1f);
        if (mp_rd_bytes(r, sl, &p) != 0) {
            t->err = 1;
            return idx;
        }
        t->nodes[idx].kind = MPV_STR;
        t->nodes[idx].v.s.p = p;
        t->nodes[idx].v.s.len = sl;
        return idx;
    }
    switch (tag) {
        case 0xc0:
            t->nodes[idx].kind = MPV_NIL;
            return idx;
        case 0xc2:
        case 0xc3:
            t->nodes[idx].kind = MPV_BOOL;
            t->nodes[idx].v.b = (tag == 0xc3);
            return idx;
        case 0xc4:
        case 0xc5:
        case 0xc6: {
            size_t bl = (tag == 0xc4) ? (size_t)mp_read_be_n(t, r, 1)
                                      : (tag == 0xc5) ? (size_t)mp_read_be_n(t, r, 2)
                                                      : (size_t)mp_read_be_n(t, r, 4);
            if (t->err || mp_rd_bytes(r, bl, &p) != 0) {
                t->err = 1;
                return idx;
            }
            t->nodes[idx].kind = MPV_BIN;
            t->nodes[idx].v.s.p = p;
            t->nodes[idx].v.s.len = bl;
            return idx;
        }
        case 0xca: {
            uint32_t bits = (uint32_t)mp_read_be_n(t, r, 4);
            if (t->err) return idx;
            float f;
            memcpy(&f, &bits, 4);
            t->nodes[idx].kind = MPV_F64;
            t->nodes[idx].v.f = (double)f;
            return idx;
        }
        case 0xcb: {
            uint64_t bits = mp_read_be_n(t, r, 8);
            if (t->err) return idx;
            double f;
            memcpy(&f, &bits, 8);
            t->nodes[idx].kind = MPV_F64;
            t->nodes[idx].v.f = f;
            return idx;
        }
        case 0xcc:
            t->nodes[idx].kind = MPV_UINT;
            t->nodes[idx].v.u = mp_read_be_n(t, r, 1);
            return idx;
        case 0xcd:
            t->nodes[idx].kind = MPV_UINT;
            t->nodes[idx].v.u = mp_read_be_n(t, r, 2);
            return idx;
        case 0xce:
            t->nodes[idx].kind = MPV_UINT;
            t->nodes[idx].v.u = mp_read_be_n(t, r, 4);
            return idx;
        case 0xcf:
            t->nodes[idx].kind = MPV_UINT;
            t->nodes[idx].v.u = mp_read_be_n(t, r, 8);
            return idx;
        case 0xd0:
            t->nodes[idx].kind = MPV_INT;
            t->nodes[idx].v.i = (int8_t)(uint8_t)mp_read_be_n(t, r, 1);
            return idx;
        case 0xd1:
            t->nodes[idx].kind = MPV_INT;
            t->nodes[idx].v.i = (int16_t)(uint16_t)mp_read_be_n(t, r, 2);
            return idx;
        case 0xd2:
            t->nodes[idx].kind = MPV_INT;
            t->nodes[idx].v.i = (int32_t)(uint32_t)mp_read_be_n(t, r, 4);
            return idx;
        case 0xd3:
            t->nodes[idx].kind = MPV_INT;
            t->nodes[idx].v.i = (int64_t)mp_read_be_n(t, r, 8);
            return idx;
        case 0xd9:
        case 0xda:
        case 0xdb: {
            size_t sl = (tag == 0xd9) ? (size_t)mp_read_be_n(t, r, 1)
                                      : (tag == 0xda) ? (size_t)mp_read_be_n(t, r, 2)
                                                      : (size_t)mp_read_be_n(t, r, 4);
            if (t->err || mp_rd_bytes(r, sl, &p) != 0) {
                t->err = 1;
                return idx;
            }
            t->nodes[idx].kind = MPV_STR;
            t->nodes[idx].v.s.p = p;
            t->nodes[idx].v.s.len = sl;
            return idx;
        }
        case 0xdc:
            t->nodes[idx].kind = MPV_ARRAY;
            t->nodes[idx].count = (size_t)mp_read_be_n(t, r, 2);
            if (t->err) return idx;
            goto read_children;
        case 0xdd:
            t->nodes[idx].kind = MPV_ARRAY;
            t->nodes[idx].count = (size_t)mp_read_be_n(t, r, 4);
            if (t->err) return idx;
            goto read_children;
        case 0xde:
            t->nodes[idx].kind = MPV_MAP;
            t->nodes[idx].count = (size_t)mp_read_be_n(t, r, 2);
            if (t->err) return idx;
            goto read_children;
        case 0xdf:
            t->nodes[idx].kind = MPV_MAP;
            t->nodes[idx].count = (size_t)mp_read_be_n(t, r, 4);
            if (t->err) return idx;
            goto read_children;
        default:
            t->err = 1;
            return idx;
    }

read_children:
    {
        if (t->nodes[idx].kind == MPV_MAP && t->nodes[idx].count > SIZE_MAX / 2) {
            t->err = 1;
            return idx;
        }
        size_t kids = (t->nodes[idx].kind == MPV_MAP) ? t->nodes[idx].count * 2
                                                       : t->nodes[idx].count;
        if (kids > r->len - r->pos) {
            t->err = 1;
            return idx;
        }
        /* Collect the child node indices first: the recursive reads interleave
         * grandchildren into the node arena, so the link table (not the node
         * arena) is what keeps a node's children contiguous. */
        size_t stack_tmp[64];
        int used_heap = (kids > 64);
        size_t *tmp = used_heap ? (size_t *)malloc(kids * sizeof(size_t)) : stack_tmp;
        if (!tmp) {
            t->err = 1;
            return idx;
        }
        for (size_t i = 0; i < kids; i++) {
            tmp[i] = mp_tree_read(t, r, depth + 1);
            if (t->err) {
                if (used_heap) free(tmp);
                return idx;
            }
        }
        if (mp_tree_grow_links(t, kids) != 0) {
            if (used_heap) free(tmp);
            t->err = 1;
            return idx;
        }
        t->nodes[idx].link_at = t->link_count;
        for (size_t i = 0; i < kids; i++) t->links[t->link_count + i] = tmp[i];
        t->link_count += kids;
        if (used_heap) free(tmp);
    }
    return idx;
}

/* Convenience accessors ------------------------------------------------ */

static const MpNode *node_child(const MpTree *t, const MpNode *n, size_t i) {
    if (!n) return NULL;
    size_t kids = (n->kind == MPV_MAP) ? n->count * 2 : n->count;
    if (i >= kids) return NULL;
    return &t->nodes[t->links[n->link_at + i]];
}

static double mp_num(const MpNode *v, double dflt) {
    if (!v) return dflt;
    switch (v->kind) {
        case MPV_UINT:
            return (double)v->v.u;
        case MPV_INT:
            return (double)v->v.i;
        case MPV_F64:
            return v->v.f;
        case MPV_BOOL:
            return v->v.b ? 1.0 : 0.0;
        default:
            return dflt;
    }
}

static int mp_bool(const MpNode *v, int dflt) {
    if (!v) return dflt;
    switch (v->kind) {
        case MPV_BOOL:
            return v->v.b;
        case MPV_UINT:
            return v->v.u != 0;
        case MPV_INT:
            return v->v.i != 0;
        case MPV_F64:
            return v->v.f != 0.0;
        default:
            return dflt;
    }
}

/* Length-aware string helpers. The MessagePack payload is NOT NUL terminated,
 * so a bare `const char *` must never be passed to strcmp/printf: a zero-length
 * string points straight at the next byte in the frame buffer and would run
 * past the end of the message. */
static int mp_str_eq(const MpNode *v, const char *s) {
    if (!v || v->kind != MPV_STR || !s) return 0;
    size_t n = strlen(s);
    if (v->v.s.len != n) return 0;
    if (n == 0) return 1;
    return memcmp(v->v.s.p, s, n) == 0;
}

/* Copies at most cap-1 bytes plus a NUL terminator. Returns the copied length. */
static size_t mp_str_copy(const MpNode *v, char *buf, size_t cap) {
    if (cap == 0) return 0;
    buf[0] = '\0';
    if (!v || v->kind != MPV_STR) return 0;
    size_t n = v->v.s.len;
    if (n > cap - 1) n = cap - 1;
    if (n > 0) memcpy(buf, v->v.s.p, n);
    buf[n] = '\0';
    return n;
}

/* ------------------------------------------------------------------ */
/* Socket / TLS / CONNECT transport                                    */
/* ------------------------------------------------------------------ */

typedef struct {
    int fd;
    SSL_CTX *ctx;
    SSL *ssl;
    int last_rcvtimeo_ms;
} Transport;

static int set_nonblock(int fd, int on) {
    int fl = fcntl(fd, F_GETFL, 0);
    if (fl < 0) return -1;
    if (on)
        fl |= O_NONBLOCK;
    else
        fl &= ~O_NONBLOCK;
    return fcntl(fd, F_SETFL, fl);
}

static int tcp_connect(const char *host, int port, int timeout_s) {
    char portbuf[16];
    snprintf(portbuf, sizeof(portbuf), "%d", port);
    struct addrinfo hints;
    memset(&hints, 0, sizeof(hints));
    hints.ai_family = AF_UNSPEC;
    hints.ai_socktype = SOCK_STREAM;
    struct addrinfo *res = NULL;
    int rc = getaddrinfo(host, portbuf, &hints, &res);
    if (rc != 0 || !res) {
        log_msg("getaddrinfo %s:%d failed: %s", host, port, gai_strerror(rc));
        return -1;
    }
    int fd = -1;
    for (struct addrinfo *ai = res; ai; ai = ai->ai_next) {
        fd = socket(ai->ai_family, ai->ai_socktype, ai->ai_protocol);
        if (fd < 0) continue;
        set_nonblock(fd, 1);
        int cr = connect(fd, ai->ai_addr, ai->ai_addrlen);
        if (cr == 0) {
            set_nonblock(fd, 0);
            int one = 1;
            setsockopt(fd, IPPROTO_TCP, TCP_NODELAY, &one, sizeof(one));
            struct timeval stv = {2, 0};
            setsockopt(fd, SOL_SOCKET, SO_SNDTIMEO, &stv, sizeof(stv));
            break;
        }
        if (errno == EINPROGRESS) {
            struct pollfd pfd;
            pfd.fd = fd;
            pfd.events = POLLOUT;
            pfd.revents = 0;
            int sel = poll(&pfd, 1, timeout_s > 0 ? timeout_s * 1000 : -1);
            if (sel > 0 && (pfd.revents & (POLLOUT | POLLERR | POLLHUP))) {
                int soerr = 0;
                socklen_t sl = sizeof(soerr);
                if (getsockopt(fd, SOL_SOCKET, SO_ERROR, &soerr, &sl) == 0 && soerr == 0) {
                    set_nonblock(fd, 0);
                    int one = 1;
                    setsockopt(fd, IPPROTO_TCP, TCP_NODELAY, &one, sizeof(one));
                    struct timeval stv = {2, 0};
                    setsockopt(fd, SOL_SOCKET, SO_SNDTIMEO, &stv, sizeof(stv));
                    break;
                }
            }
        }
        close(fd);
        fd = -1;
    }
    freeaddrinfo(res);
    return fd;
}

static int write_all_fd(int fd, const uint8_t *p, size_t n) {
    size_t off = 0;
    double deadline = now_monotonic() + 2.0;
    while (off < n) {
        ssize_t w = write(fd, p + off, n - off);
        if (w > 0) {
            off += (size_t)w;
            continue;
        }
        if (w < 0 && errno == EINTR) continue;
        if (w < 0 && (errno == EAGAIN || errno == EWOULDBLOCK)) {
            double rem = deadline - now_monotonic();
            if (rem <= 0.0) return -1;
            int wait_ms = (int)(rem * 1000.0);
            if (wait_ms > 50) wait_ms = 50;
            if (wait_ms < 1) wait_ms = 1;
            struct pollfd pfd;
            pfd.fd = fd;
            pfd.events = POLLOUT;
            pfd.revents = 0;
            int pr = poll(&pfd, 1, wait_ms);
            if (pr < 0 && errno != EINTR) return -1;
            continue;
        }
        return -1;
    }
    return 0;
}

static int transport_write(Transport *t, const uint8_t *p, size_t n) {
    if (t->ssl) {
        size_t off = 0;
        double deadline = now_monotonic() + 2.0;
        while (off < n) {
            int w = SSL_write(t->ssl, p + off, (int)(n - off));
            if (w > 0) {
                off += (size_t)w;
                continue;
            }
            int err = SSL_get_error(t->ssl, w);
            if (err == SSL_ERROR_WANT_READ || err == SSL_ERROR_WANT_WRITE) {
                double rem = deadline - now_monotonic();
                if (rem <= 0.0) return -1;
                int wait_ms = (int)(rem * 1000.0);
                if (wait_ms > 50) wait_ms = 50;
                if (wait_ms < 1) wait_ms = 1;
                struct pollfd pfd;
                pfd.fd = t->fd;
                pfd.events = (err == SSL_ERROR_WANT_READ) ? POLLIN : POLLOUT;
                pfd.revents = 0;
                int pr = poll(&pfd, 1, wait_ms);
                if (pr < 0 && errno != EINTR) return -1;
                continue;
            }
            return -1;
        }
        return 0;
    }
    return write_all_fd(t->fd, p, n);
}

/* Reads up to n bytes. Returns >0 bytes read, 0 on clean EOF, -1 on error,
 * -2 on timeout. */
static int transport_read(Transport *t, uint8_t *p, size_t n, int timeout_ms) {
    if (t->ssl) {
        if (timeout_ms > 0 && SSL_pending(t->ssl) == 0) {
            struct pollfd pfd;
            pfd.fd = t->fd;
            pfd.events = POLLIN;
            pfd.revents = 0;
            int pr = poll(&pfd, 1, timeout_ms);
            if (pr == 0) return -2;
            if (pr < 0) return (errno == EINTR) ? -2 : -1;
        }
        if (timeout_ms > 0 && t->last_rcvtimeo_ms != timeout_ms) {
            struct timeval tv;
            tv.tv_sec = timeout_ms / 1000;
            tv.tv_usec = (timeout_ms % 1000) * 1000;
            setsockopt(t->fd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));
            t->last_rcvtimeo_ms = timeout_ms;
        }
        int r = SSL_read(t->ssl, p, (int)n);
        if (r > 0) return r;
        int err = SSL_get_error(t->ssl, r);
        if (err == SSL_ERROR_ZERO_RETURN) return 0;
        if (err == SSL_ERROR_WANT_READ || err == SSL_ERROR_WANT_WRITE) return -2;
        if (err == SSL_ERROR_SYSCALL &&
            (errno == EAGAIN || errno == EWOULDBLOCK || errno == EINTR)) {
            return -2;
        }
        return -1;
    }
    if (timeout_ms > 0) {
        struct pollfd pfd;
        pfd.fd = t->fd;
        pfd.events = POLLIN;
        pfd.revents = 0;
        int pr = poll(&pfd, 1, timeout_ms);
        if (pr == 0) return -2;
        if (pr < 0) return (errno == EINTR) ? -2 : -1;
    }
    ssize_t r = read(t->fd, p, n);
    if (r > 0) return (int)r;
    if (r == 0) return 0;
    if (errno == EINTR || errno == EAGAIN || errno == EWOULDBLOCK) return -2;
    return -1;
}

static int transport_read_line(Transport *t, char *buf, size_t cap, int timeout_ms) {
    size_t len = 0;
    while (len + 1 < cap) {
        int r = transport_read(t, (uint8_t *)buf + len, 1, timeout_ms);
        if (r == 1) {
            if (buf[len] == '\n') {
                buf[len] = '\0';
                if (len > 0 && buf[len - 1] == '\r') buf[len - 1] = '\0';
                return (int)len;
            }
            len++;
            continue;
        }
        if (r == 0) return -1;
        if (r == -2) {
            if (len > 0) {
                buf[len] = '\0';
                return (int)len;
            }
            return -2;
        }
        return -1;
    }
    buf[cap - 1] = '\0';
    return (int)len;
}

/* HTTP CONNECT through the edge CONNECT proxy (or any CONNECT proxy).
 * proxy_url format: http://[user:pass@]host:port */
/* SOCKS5 CONNECT (RFC 1928) with no auth. Used for the WARP egress pool,
 * whose members are socks5h://127.0.0.1:1110X pinned listeners. */
static int read_all_fd_timeout(int fd, uint8_t *buf, size_t n, int timeout_ms) {
    size_t got = 0;
    double deadline = now_monotonic() + (double)timeout_ms / 1000.0;
    while (got < n) {
        double rem = deadline - now_monotonic();
        if (rem <= 0.0) return -1;
        int wait_ms = (int)(rem * 1000.0);
        if (wait_ms < 1) wait_ms = 1;
        struct pollfd pfd;
        pfd.fd = fd;
        pfd.events = POLLIN;
        pfd.revents = 0;
        int pr = poll(&pfd, 1, wait_ms);
        if (pr < 0) {
            if (errno == EINTR) continue;
            return -1;
        }
        if (pr == 0) return -1;
        ssize_t r = read(fd, buf + got, n - got);
        if (r > 0) {
            got += (size_t)r;
            continue;
        }
        if (r < 0 && errno == EINTR) continue;
        return -1;
    }
    return 0;
}

static int socks5_connect(const char *proxy_host, int proxy_port, const char *target_host,
                          int target_port, char *peer_out, size_t peer_cap) {
    int fd = tcp_connect(proxy_host, proxy_port, 10);
    if (fd < 0) return -1;

    /* Greeting: offer "no authentication". */
    uint8_t greet[3] = {0x05, 0x01, 0x00};
    if (write_all_fd(fd, greet, sizeof(greet)) != 0) {
        close(fd);
        return -1;
    }
    uint8_t resp[2];
    if (read_all_fd_timeout(fd, resp, sizeof(resp), 10000) != 0) {
        close(fd);
        return -1;
    }
    if (resp[0] != 0x05 || resp[1] != 0x00) {
        log_msg("SOCKS5 handshake rejected: ver=%u method=%u", resp[0], resp[1]);
        close(fd);
        return -1;
    }

    /* CONNECT request with a domain name address type. */
    size_t hlen = strlen(target_host);
    if (hlen > 255) {
        close(fd);
        return -1;
    }
    uint8_t req[262];
    size_t n = 0;
    req[n++] = 0x05; /* version */
    req[n++] = 0x01; /* CONNECT */
    req[n++] = 0x00; /* reserved */
    req[n++] = 0x03; /* address type: domain name */
    req[n++] = (uint8_t)hlen;
    memcpy(req + n, target_host, hlen);
    n += hlen;
    req[n++] = (uint8_t)((target_port >> 8) & 0xff);
    req[n++] = (uint8_t)(target_port & 0xff);
    if (write_all_fd(fd, req, n) != 0) {
        close(fd);
        return -1;
    }
    uint8_t rep[10];
    if (read_all_fd_timeout(fd, rep, 4, 15000) != 0) {
        close(fd);
        return -1;
    }
    if (rep[0] != 0x05 || rep[1] != 0x00) {
        log_msg("SOCKS5 CONNECT to %s:%d failed: rep=%u", target_host, target_port, rep[1]);
        close(fd);
        return -1;
    }
    /* Drain the bound address. */
    size_t addr_len = 0;
    if (rep[3] == 0x01) addr_len = 4;
    else if (rep[3] == 0x04) addr_len = 16;
    else if (rep[3] == 0x03) {
        uint8_t l;
        if (read_all_fd_timeout(fd, &l, 1, 5000) != 0) {
            close(fd);
            return -1;
        }
        addr_len = l;
    } else {
        log_msg("SOCKS5 CONNECT invalid ATYP=%u", rep[3]);
        close(fd);
        return -1;
    }
    uint8_t discard[256];
    size_t remain = addr_len + 2;
    while (remain > 0) {
        size_t take = remain < sizeof(discard) ? remain : sizeof(discard);
        if (read_all_fd_timeout(fd, discard, take, 5000) != 0) {
            close(fd);
            return -1;
        }
        remain -= take;
    }
    snprintf(peer_out, peer_cap, "%.*s:%d", (int)(peer_cap > 24 ? peer_cap - 24 : 8), target_host,
             target_port);
    return fd;
}

static int http_connect(const char *proxy_url, const char *target_host, int target_port,
                        char *peer_out, size_t peer_cap) {
    char host[256], user[384], pass[384];
    int port = 0;
    user[0] = pass[0] = '\0';
    const char *rest = proxy_url;
    int is_socks = 0;
    if (strncmp(rest, "socks5://", 9) == 0) {
        rest += 9;
        is_socks = 1;
    } else if (strncmp(rest, "socks5h://", 10) == 0) {
        rest += 10;
        is_socks = 1;
    } else if (strncmp(rest, "http://", 7) == 0) {
        rest += 7;
    }
    const char *at = strrchr(rest, '@');
    const char *hostpart = rest;
    if (at) {
        hostpart = at + 1;
        char cred[384];
        size_t n = (size_t)(at - rest);
        if (n >= sizeof(cred)) n = sizeof(cred) - 1;
        memcpy(cred, rest, n);
        cred[n] = '\0';
        char *colon = strchr(cred, ':');
        if (colon) {
            *colon = '\0';
            snprintf(user, sizeof(user), "%s", cred);
            snprintf(pass, sizeof(pass), "%s", colon + 1);
        } else {
            snprintf(user, sizeof(user), "%s", cred);
        }
    }
    {
        const char *colon = strrchr(hostpart, ':');
        if (colon) {
            size_t n = (size_t)(colon - hostpart);
            if (n >= sizeof(host)) n = sizeof(host) - 1;
            memcpy(host, hostpart, n);
            host[n] = '\0';
            port = atoi(colon + 1);
        } else {
            snprintf(host, sizeof(host), "%s", hostpart);
            port = 80;
        }
    }
    if (port <= 0) port = is_socks ? 1080 : 80;

    if (is_socks)
        return socks5_connect(host, port, target_host, target_port, peer_out, peer_cap);

    int fd = tcp_connect(host, port, 10);
    if (fd < 0) return -1;

    char req[1024];
    int req_len = 0;
    if (user[0] || pass[0]) {
        /* Build Basic credential: base64(user:pass) */
        char raw[400];
        int raw_len = snprintf(raw, sizeof(raw), "%s:%s", user, pass);
        uint8_t enc[600];
        size_t enc_len = 0;
        static const char *b64 =
            "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
        size_t i = 0;
        while ((size_t)i + 2 < (size_t)raw_len && enc_len + 4 <= sizeof(enc)) {
            uint32_t v = ((uint32_t)(uint8_t)raw[i] << 16) | ((uint32_t)(uint8_t)raw[i + 1] << 8) |
                         (uint32_t)(uint8_t)raw[i + 2];
            enc[enc_len++] = (uint8_t)b64[(v >> 18) & 0x3f];
            enc[enc_len++] = (uint8_t)b64[(v >> 12) & 0x3f];
            enc[enc_len++] = (uint8_t)b64[(v >> 6) & 0x3f];
            enc[enc_len++] = (uint8_t)b64[v & 0x3f];
            i += 3;
        }
        if ((size_t)i < (size_t)raw_len && enc_len + 4 <= sizeof(enc)) {
            uint32_t v = (uint32_t)(uint8_t)raw[i] << 16;
            int rem = (int)raw_len - (int)i;
            if (rem == 2) v |= (uint32_t)(uint8_t)raw[i + 1] << 8;
            enc[enc_len++] = (uint8_t)b64[(v >> 18) & 0x3f];
            enc[enc_len++] = (uint8_t)b64[(v >> 12) & 0x3f];
            enc[enc_len++] = (rem == 2) ? (uint8_t)b64[(v >> 6) & 0x3f] : (uint8_t)'=';
            enc[enc_len++] = '=';
        }
        enc[enc_len] = '\0';
        req_len = snprintf(req, sizeof(req),
                           "CONNECT %s:%d HTTP/1.1\r\n"
                           "Host: %s:%d\r\n"
                           "Proxy-Authorization: Basic %s\r\n"
                           "Proxy-Connection: keep-alive\r\n"
                           "\r\n",
                           target_host, target_port, target_host, target_port, (const char *)enc);
    } else {
        req_len = snprintf(req, sizeof(req),
                           "CONNECT %s:%d HTTP/1.1\r\n"
                           "Host: %s:%d\r\n"
                           "Proxy-Connection: keep-alive\r\n"
                           "\r\n",
                           target_host, target_port, target_host, target_port);
    }
    if (req_len <= 0 || (size_t)req_len >= sizeof(req)) {
        close(fd);
        return -1;
    }
    if (write_all_fd(fd, (const uint8_t *)req, (size_t)req_len) != 0) {
        close(fd);
        return -1;
    }
    char line[1024];
    int n = transport_read_line(&(Transport){fd, NULL, NULL, -1}, line, sizeof(line), 15000);
    if (n <= 0 || strstr(line, " 200") == NULL) {
        log_msg("CONNECT %s:%d via proxy failed: %s", target_host, target_port, line);
        close(fd);
        return -1;
    }
    /* Drain remaining headers. */
    while (n > 0) {
        n = transport_read_line(&(Transport){fd, NULL, NULL, -1}, line, sizeof(line), 5000);
        if (n <= 0) break;
        if (n == 0) break;
        if (line[0] == '\0') break;
    }
    snprintf(peer_out, peer_cap, "%.*s:%d", (int)(peer_cap > 24 ? peer_cap - 24 : 8), target_host,
             target_port);
    return fd;
}

static void ssl_close(Transport *t) {
    if (t && t->ssl) {
        SSL_shutdown(t->ssl);
        SSL_free(t->ssl);
        t->ssl = NULL;
    }
}

static int start_tls(Transport *t, const char *sni) {
    static SSL_CTX *g_ctx = NULL;
    if (!g_ctx) {
        g_ctx = SSL_CTX_new(TLS_client_method());
        if (!g_ctx) {
            log_msg("SSL_CTX_new failed");
            return -1;
        }
        SSL_CTX_set_min_proto_version(g_ctx, TLS1_2_VERSION);
        const char *insec = getenv("KN_TLS_INSECURE");
        if (insec && atoi(insec) != 0) {
            SSL_CTX_set_verify(g_ctx, SSL_VERIFY_NONE, NULL);
        } else {
            SSL_CTX_set_verify(g_ctx, SSL_VERIFY_PEER, NULL);
        }
        SSL_CTX_set_default_verify_paths(g_ctx);
    }
    t->ctx = g_ctx;
    t->ssl = SSL_new(g_ctx);
    if (!t->ssl) {
        log_msg("SSL_new failed");
        return -1;
    }
    if (sni && *sni) {
        SSL_set_tlsext_host_name(t->ssl, sni);
        X509_VERIFY_PARAM *param = SSL_get0_param(t->ssl);
        X509_VERIFY_PARAM_set_hostflags(param, X509_CHECK_FLAG_NO_PARTIAL_WILDCARDS);
        if (!SSL_set1_host(t->ssl, sni)) {
            log_msg("SSL_set1_host(%s) failed", sni);
            ssl_close(t);
            return -1;
        }
    }
    SSL_set_fd(t->ssl, t->fd);
    if (SSL_connect(t->ssl) != 1) {
        unsigned long e = ERR_get_error();
        char ebuf[256];
        ERR_error_string_n(e, ebuf, sizeof(ebuf));
        log_msg("SSL_connect failed: %s", ebuf);
        ssl_close(t);
        return -1;
    }
    return 0;
}

/* ------------------------------------------------------------------ */
/* WebSocket framing                                                   */
/* ------------------------------------------------------------------ */

static int g_ah_trace = -1;

static void ws_mask(uint8_t *data, size_t len, const uint8_t mask[4]) {
    size_t i = 0;
    uint32_t m32;
    memcpy(&m32, mask, 4);
    uint64_t m64 = ((uint64_t)m32 << 32) | (uint64_t)m32;
    for (; i + 8 <= len; i += 8) {
        uint64_t v;
        memcpy(&v, data + i, 8);
        v ^= m64;
        memcpy(data + i, &v, 8);
    }
    for (; i + 4 <= len; i += 4) {
        uint32_t v;
        memcpy(&v, data + i, 4);
        v ^= m32;
        memcpy(data + i, &v, 4);
    }
    for (; i < len; i++) {
        data[i] ^= mask[i & 3];
    }
}

static int ws_send_frame(Transport *t, uint8_t opcode, const uint8_t *payload, size_t len) {
    uint8_t stack_buf[4096 + 14];
    size_t hlen = 0;
    uint8_t mask[4];
    ws_mask_next4(mask);
    if (len < 126)
        hlen = 6;
    else if (len <= 0xffff)
        hlen = 8;
    else
        hlen = 14;
    size_t total = hlen + len;
    int used_heap = (total > sizeof(stack_buf));
    uint8_t *buf = used_heap ? (uint8_t *)malloc(total) : stack_buf;
    if (!buf) return -1;
    size_t off = 0;
    buf[off++] = (uint8_t)(0x80 | (opcode & 0x0f));
    if (len < 126) {
        buf[off++] = (uint8_t)(0x80 | len);
    } else if (len <= 0xffff) {
        buf[off++] = 0x80 | 126;
        buf[off++] = (uint8_t)(len >> 8);
        buf[off++] = (uint8_t)(len & 0xff);
    } else {
        buf[off++] = 0x80 | 127;
        for (int i = 7; i >= 0; i--) buf[off++] = (uint8_t)(((uint64_t)len >> (i * 8)) & 0xff);
    }
    buf[off++] = mask[0];
    buf[off++] = mask[1];
    buf[off++] = mask[2];
    buf[off++] = mask[3];
    if (len > 0 && payload) {
        memcpy(buf + off, payload, len);
        ws_mask(buf + off, len, mask);
    }
    int rc = transport_write(t, buf, total);
    if (used_heap) free(buf);
    return rc;
}

static int ws_send_binary(Transport *t, const uint8_t *payload, size_t len) {
    return ws_send_frame(t, 0x02, payload, len);
}

static int ws_send_control(Transport *t, uint8_t opcode, const uint8_t *payload, size_t len) {
    if (len > 125) len = 125;
    return ws_send_frame(t, opcode, payload, len);
}

/* Reads exactly n bytes within budget_ms once a frame header has started.
 * Returns 1 on success, -1 on EOF, error, or deadline expiry (avoids WS desync). */
static int ws_read_exact(Transport *t, uint8_t *dst, size_t n, int budget_ms) {
    size_t got = 0;
    double deadline = now_monotonic() + (double)budget_ms / 1000.0;
    while (got < n) {
        double rem_ms = (deadline - now_monotonic()) * 1000.0;
        if (rem_ms <= 0.0) return -1;
        int step_ms = (int)rem_ms;
        if (step_ms > 100) step_ms = 100;
        if (step_ms < 1) step_ms = 1;
        int r = transport_read(t, dst + got, n - got, step_ms);
        if (r > 0) {
            got += (size_t)r;
            continue;
        }
        if (r == -2) continue;
        return -1;
    }
    return 1;
}

/* Reads one raw RFC 6455 frame. Returns 1 on success, -1 on error/EOF, -2 on timeout. */
static int ws_read_single_frame(Transport *t, uint8_t *out, size_t cap, size_t *out_len,
                                uint8_t *out_opcode, uint8_t *out_fin, int timeout_ms) {
    uint8_t b[2];
    int r = transport_read(t, b, 2, timeout_ms);
    if (r <= 0) return r == 0 ? -1 : r;
    if (r == 1) {
        if (ws_read_exact(t, b + 1, 1, 1000) != 1) return -1;
    }
    uint8_t fin = (uint8_t)(b[0] & 0x80);
    uint8_t opcode = (uint8_t)(b[0] & 0x0f);
    uint8_t masked = (uint8_t)(b[1] & 0x80);
    uint64_t len = (uint64_t)(b[1] & 0x7f);
    if (len == 126) {
        uint8_t x[2];
        if (ws_read_exact(t, x, 2, 1000) != 1) return -1;
        len = ((uint64_t)x[0] << 8) | x[1];
    } else if (len == 127) {
        uint8_t x[8];
        if (ws_read_exact(t, x, 8, 1000) != 1) return -1;
        len = 0;
        for (int i = 0; i < 8; i++) len = (len << 8) | x[i];
    }
    if (len > WS_MAX_FRAME) {
        log_msg("ws frame too large: %llu", (unsigned long long)len);
        return -1;
    }
    uint8_t mask[4] = {0, 0, 0, 0};
    if (masked) {
        if (ws_read_exact(t, mask, 4, 1000) != 1) return -1;
    }
    if (len > cap) {
        log_msg("ws frame %llu exceeds cap %zu", (unsigned long long)len, cap);
        return -1;
    }
    if (len > 0) {
        if (ws_read_exact(t, out, (size_t)len, 1000) != 1) return -1;
    }
    if (masked) ws_mask(out, (size_t)len, mask);
    *out_len = (size_t)len;
    *out_opcode = opcode;
    *out_fin = fin;
    return 1;
}

/* Reads one complete WS message, assembling RFC 6455 continuation frames
 * (fin == 0 / opcode 0x00). Returns 1 on a message (opcode in *out_opcode),
 * -1 on error/EOF, -2 on timeout or ignored orphan continuation. */
static int ws_read_frame(Transport *t, uint8_t *out, size_t cap, size_t *out_len,
                         uint8_t *out_opcode, int timeout_ms) {
    uint8_t fin = 0, opcode = 0;
    size_t flen = 0;
    int r = ws_read_single_frame(t, out, cap, &flen, &opcode, &fin, timeout_ms);
    if (r <= 0) return r;
    if (fin && opcode != 0x00) {
        *out_len = flen;
        *out_opcode = opcode;
        return 1;
    }
    if (opcode == 0x00) {
        /* Orphan continuation frame without an active fragmented message. */
        *out_len = 0;
        *out_opcode = 0x00;
        return -2;
    }
    if (opcode >= 0x08) {
        *out_len = flen;
        *out_opcode = opcode;
        return 1;
    }
    uint8_t msg_opcode = opcode;
    size_t total = flen;
    while (!fin) {
        uint8_t c_fin = 0, c_op = 0;
        size_t c_len = 0;
        int cr = ws_read_single_frame(t, out + total, cap - total, &c_len, &c_op, &c_fin, 1000);
        if (cr <= 0) return -1;
        if (c_op == 0x00) {
            total += c_len;
            fin = c_fin;
        } else if (c_op == 0x09) {
            size_t plen = c_len < 125 ? c_len : 125;
            ws_send_control(t, 0x0A, out + total, plen);
        } else if (c_op == 0x0A) {
            /* Ignore interleaved pong while assembling fragments. */
        } else if (c_op == 0x08) {
            if (c_len > 0) memmove(out, out + total, c_len);
            *out_len = c_len;
            *out_opcode = 0x08;
            return 1;
        } else {
            log_msg("ws unexpected opcode 0x%02x during continuation", c_op);
            return -1;
        }
    }
    *out_len = total;
    *out_opcode = msg_opcode;
    return 1;
}

/* The shipped client sends a real Chrome UA. The matchmaker and the
 * lobby both look at it, so do not send a bot-flavoured one. */
#define KN_BROWSER_UA \
    "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 " \
    "(KHTML, like Gecko) Chrome/158.0.0.0 Safari/537.36"

/* ------------------------------------------------------------------ */
/* Krunker protocol state                                              */
/* ------------------------------------------------------------------ */

typedef struct {
    int32_t sid;
    char socket_id[64];
    char name[48];
    double x, y, z;
    double yaw, pitch;
    double vx, vy, vz;
    int hp;
    int max_hp;
    int class_index;
    int team;
    int on_ground;
    int weapon;
    int is_bot_wire;
    int seen;
    /* UPDATE_LEADERS ("7"): the player's score, kills, deaths, streak. */
    int score;
    int kills;
    int deaths;
    int streak;
    /* UPDATE_AMMO ("uamo"): rounds in the magazine and in reserve. */
    int ammo;
    int max_ammo;
    int ammo_reserve;
    int ammo_seen;
    /* SHOW_TRACER ("9"): the last tracer end point fired by this player. */
    double tracer_x, tracer_y, tracer_z;
    int tracer_seen;
    /* Crouch value (0..1) as carried in the UPDATE_PLAYERS block. */
    double crouch;
    /* Join tick and leave tick for the roster in the match header. */
    long long join_tick;
    long long leave_tick;
    /* Tick of the last time this peer was seen, for "time since last seen". */
    long long last_seen_tick;
    /* Client-side predicted position, for prediction error analysis. */
    double pred_x, pred_y, pred_z;
    int pred_valid;
} Peer;

/* ------------------------------------------------------------------ */
/* Capture widening: raw frames, events, per-tick peer state          */
/* ------------------------------------------------------------------ */

/* One raw S2C frame, kept verbatim so a future analyzer can re-derive
 * anything the shipped decoder decided to skip. */
#define RAW_FRAME_MAX 64
#define RAW_ARG_MAX 24
typedef struct {
    char type[16];          /* literal wire type string, e.g. "k", "ai" */
    int argc;
    int arg_kind[RAW_ARG_MAX];
    double arg_num[RAW_ARG_MAX];
    char arg_str[RAW_ARG_MAX][48];
    int arg_is_str[RAW_ARG_MAX];
} RawFrame;

/* One capture event, with the tick it happened on. */
#define EVENT_MAX 128
#define EVENT_NAME_MAX 24
typedef struct {
    long long tick;
    char kind[EVENT_NAME_MAX];
    int sid;
    int killer_sid;
    char killer_name[48];
    int victim_sid;
    char victim_name[48];
    int weapon_id;
    double amount;
    char extra[64];
} CaptureEvent;

#define PEER_SNAP_MAX 32
typedef struct {
    int32_t sid;
    int player_id;
    char name[48];
    int class_index;
    int team;
    int score;
    int kills;
    int deaths;
    int streak;
    int ammo;
    int max_ammo;
    int ammo_seen;
    double x, y, z;
    double vx, vy, vz;
    double yaw, pitch;
    double hp, max_hp;
    int weapon;
    int on_ground;
    double crouch;
    long long tick;
} PeerSnapshot;

typedef struct {
    FILE *fp;
    size_t bytes;
    size_t total_bytes;
    size_t seg_max_bytes;
    size_t total_max_bytes;
    uint32_t segment_index;
    uint32_t segments_opened;
    uint64_t records;
    uint64_t dropped;
    int failed;
    int limit_hit;
    char base_path[1200];
    char current_path[1280];
    char meta_prefix[2048];
} Shard;

typedef struct {
    uint32_t seq;
    double yaw;
    double pitch;
    double dt_ms;
    int move_dir;
    int jump;
    int crouch;
} InputHist;

typedef struct {
    Shard shard;
    char session_nonce[33];
    char title[16];
    int profile_id;
    char match_id[128];
    char round_id[64];
    char room_id[64];
    char map_name[64];
    int map_index;
    char self_socket_id[64];
    char player_name[48];
    int class_index;
    int self_sid;
    int self_sid_known;
    int self_peer_idx;
    int self_dead;
    int killer_sid;
    double respawn_at;
    int round_ended;
    Peer peers[MAX_PEERS];
    int peer_count;
    uint8_t ah_num;
    uint64_t input_seq;
    double t0;
    int64_t t0_ms;
    int64_t first_t_ms;
    int64_t last_t_ms;
    uint64_t frame_counts[256];
    int64_t last_sync_t_ms;
    int trace;
    uint64_t policy_driven;
    int64_t last_add_t_ms;
    uint64_t s2c_total;
    uint64_t c2s_total;
    uint64_t decode_errors;
    int last_move_dir;
    int last_shoot;
    int last_ads;
    int last_jump;
    int last_reload;
    int last_crouch;
    uint64_t kills_seen;
    uint64_t damage_seen;
    char peer_addrs[MAX_PEERS][320];
    int peer_addr_count;
    char local_addr[320];
    /* Index of the weapon field inside an UPDATE_PLAYERS ("k") 13-slot block.
     * -1 means "not autodetected yet". The in-house server puts it at 9, the
     * public krunker.io lobby at 12. */
    int weapon_index;
    /* Set once we have seen a "k" frame so we only autodetect once. */
    int weapon_index_locked;
    /* Unhandled S2C frame types, one flag per leading byte. */
    unsigned char unknown_seen[256];
    uint64_t unknown_frames;
    /* UPDATE_TIMER ("t") state. */
    char timer_text[32];
    int64_t timer_ms;
    struct timespec deadline;
    /* SYNC_FAILED ("f") counter and the resync flag it sets. */
    uint64_t sync_failed;
    int need_resync;
    double input_dt_accum;
    /* UPDATE_LEADERS ("7") counter. */
    uint64_t leader_updates;
    /* ENTER_GAME ("frs") seen. */
    int entered_game;
    /* INST_ID ("inst-id") assigned by the server. */
    char instance_id[64];
    /* Counters for the public frames we accept but do not act on yet. */
    uint64_t feature_frames;
    uint64_t misc_frames;
    /* SOCKET_PING_RESULT ("pir"): round trip time in ms. */
    int64_t server_ping_ms;
    /* UID ("uid") assigned to this anonymous session. */
    char uid[64];
    /* TEAM_SCORE ("ts"). */
    int team_score_a;
    int team_score_b;
    /* How many times the lobby rejected our enter ("fe"). */
    uint64_t enter_rejected;
    /* Custom-lobby rejection & spawn watchdog state. */
    int init_seen;
    int reject_custom;
    int enter_attempts;
    double init_seen_mono;
    double enter_sent_mono;
    /* Anti-inactivity keepalive state. */
    double last_active_input_mono;
    double last_sent_yaw_milli;
    double last_sent_pitch_milli;
    int last_sent_shoot;
    int last_sent_ads;
    int last_sent_reload;
    uint64_t ads_ticks;
    int keepalive_pulse;
    /* ADD_CHAT ("ch") / ADD_CHAT_I18N ("chi") counters and recent chat ring. */
    uint64_t chat_frames;
    char last_chat[256];
    char chat_ring[8][160];
    int chat_ring_count;
    int chat_ring_head;
    /* PLAYER_SOUND ("s") counter. */
    uint64_t sound_frames;
    /* SHOW_TRACER ("9") counter. */
    uint64_t tracer_frames;
    /* AAI (the AI roster) counter. */
    uint64_t aai_frames;
    /* AI (bot positions) counter. */
    uint64_t ai_frames;

    /* ---- capture widening (schema c11_krunker_v3) ---- */
    /* Monotonic tick index, one per emitted row. */
    long long tick;
    /* Raw frames seen since the last row was written. */
    RawFrame raw[RAW_FRAME_MAX];
    int raw_count;
    /* Events seen since the last row was written. */
    CaptureEvent events[EVENT_MAX];
    int event_count;
    /* Total events for the session, for the summary. */
    uint64_t events_total;
    /* Peer snapshots at capture rate for the next row. */
    PeerSnapshot snap[PEER_SNAP_MAX];
    int snap_count;
    /* The self player prediction, filled by the policy hook. */
    double pred_x, pred_y, pred_z;
    int pred_valid;
    /* Visual reconciliation offset between predicted and server "l" self pos. */
    double pred_corr_x, pred_corr_y, pred_corr_z;
    /* Session timing for the summary and the sidecar header. */
    char started_utc[32];
    char ended_utc[32];
    /* Wall-clock ms of the last authoritative self position update ("l" or "k"). */
    int64_t last_self_pos_t_ms;
    /* The map index the server reported for this match. */
    int map_index_seen;
    /* The last server error frame text, e.g. "Socket error" or
     * "CONNECTION LIMITED". Empty when the server never sent an error. */
    char server_error[64];
    /* Set when the server sent an error frame. */
    int server_error_seen;
    /* The number of times the server sent an error frame. */
    uint64_t server_error_count;
    /* The achieved session span in milliseconds. */
    long long span_ms;
    /* End reason for this session: duration_reached, server_error,
     * server_close_frame, peer_closed, transport_error, or session_cap_rejoin. */
    char end_reason[64];
    /* Diagnostic ablation flags copied from KrConfig. */
    int no_heartbeat;
    /* The region the session ran in. */
    char region[32];

    /* ---- Real RTT / ping measurement (CLOCK_MONOTONIC) + live FPS ---- */
#define RTT_RING_SZ 256
#define RTT_SAMPLES_MAX 2048
#define WS_PING_RING_SZ 4
    uint32_t input_sent_seq[RTT_RING_SZ];
    double input_sent_mono[RTT_RING_SZ];
    InputHist input_hist[64];
    uint32_t last_sent_seq;
    uint32_t ws_ping_token;
    uint32_t ws_ping_tokens[WS_PING_RING_SZ];
    double ws_ping_sent_monos[WS_PING_RING_SZ];
    double po_sent_mono;
    double ping_ms; /* latest real measured RTT in ms, -1.0 until measured */
    double rtt_min_ms;
    double rtt_max_ms;
    double rtt_sum_ms;
    uint64_t rtt_count;
    double rtt_samples[RTT_SAMPLES_MAX];
    int rtt_sample_count;
    double fps;
    double fps_window_start_mono;
    uint64_t fps_window_ticks;
    /* Reusable per-session buffers to avoid per-tick/per-frame heap churn. */
    MpBuf c2s_buf;
    MpTree s2c_tree;

    /* Zero-disk Unix datagram live feed sender targeting /var/lib/krunkbots/live_feed.sock. */
    int live_fd;
    struct sockaddr_un live_addr;
    char shard_match_id[128];

    /* Remote control UNIX SOCK_DGRAM socket state. */
    int ctrl_fd;
    char ctrl_sock_path[128];
    int manual_control;
    double manual_last_mono;
    double manual_yaw;
    double manual_pitch;
    int manual_yaw_init;
    int manual_move_dir;
    int manual_jump;
    int manual_crouch;
    int manual_shoot;
    int manual_ads;
    int manual_reload;
} KrState;

static void record_rtt_sample(KrState *st, double rtt_ms) {
    if (!isfinite(rtt_ms) || rtt_ms <= 0.0 || rtt_ms >= 10000.0) return;
    st->ping_ms = rtt_ms;
    if (st->rtt_count == 0 || rtt_ms < st->rtt_min_ms) st->rtt_min_ms = rtt_ms;
    if (st->rtt_count == 0 || rtt_ms > st->rtt_max_ms) st->rtt_max_ms = rtt_ms;
    st->rtt_sum_ms += rtt_ms;
    st->rtt_count++;
    if (st->rtt_sample_count < RTT_SAMPLES_MAX) {
        st->rtt_samples[st->rtt_sample_count++] = rtt_ms;
    } else {
        st->rtt_samples[(st->rtt_count - 1) % RTT_SAMPLES_MAX] = rtt_ms;
    }
}

static int cmp_double_asc(const void *a, const void *b) {
    double da = *(const double *)a;
    double db = *(const double *)b;
    return (da > db) - (da < db);
}

static void compute_rtt_stats(const KrState *st, double *out_min, double *out_med,
                              double *out_p95, double *out_max) {
    if (st->rtt_sample_count <= 0) {
        *out_min = -1.0;
        *out_med = -1.0;
        *out_p95 = -1.0;
        *out_max = -1.0;
        return;
    }
    double sorted[RTT_SAMPLES_MAX];
    int n = st->rtt_sample_count;
    memcpy(sorted, st->rtt_samples, (size_t)n * sizeof(double));
    qsort(sorted, (size_t)n, sizeof(double), cmp_double_asc);
    *out_min = sorted[0];
    *out_max = sorted[n - 1];
    *out_med = sorted[n / 2];
    int idx95 = (int)((double)(n - 1) * 0.95);
    if (idx95 < 0) idx95 = 0;
    if (idx95 >= n) idx95 = n - 1;
    *out_p95 = sorted[idx95];
}

static int shard_build_path(const char *base_path, uint32_t seg_idx, char *out, size_t out_cap) {
    int n;
    if (seg_idx == 0) {
        n = snprintf(out, out_cap, "%s.jsonl", base_path);
    } else {
        n = snprintf(out, out_cap, "%s_part%04u.jsonl", base_path, seg_idx);
    }
    return (n > 0 && (size_t)n < out_cap) ? 0 : -1;
}

static int shard_open_segment(KrState *st, uint32_t seg_idx, const char *prev_name) {
    char path[1280];
    if (shard_build_path(st->shard.base_path, seg_idx, path, sizeof(path)) != 0) {
        st->shard.failed = 1;
        return -1;
    }
    FILE *fp = fopen(path, "wb");
    if (!fp) {
        log_msg("cannot open shard segment %s: %s", path, strerror(errno));
        st->shard.failed = 1;
        return -1;
    }
    setvbuf(fp, NULL, _IOFBF, 65536);

    size_t meta_bytes = 0;
    if (st->shard.meta_prefix[0]) {
        char mline[2400];
        int mn;
        if (seg_idx == 0) {
            mn = snprintf(mline, sizeof(mline), "%s,\"segment\":%u}\n",
                          st->shard.meta_prefix, seg_idx);
        } else {
            mn = snprintf(mline, sizeof(mline), "%s,\"segment\":%u,\"segment_prev\":\"%s\"}\n",
                          st->shard.meta_prefix, seg_idx, prev_name ? prev_name : "");
        }
        if (mn > 0 && (size_t)mn < sizeof(mline)) {
            if (fwrite(mline, 1, (size_t)mn, fp) != (size_t)mn) {
                log_msg("cannot write meta header to shard segment %s", path);
                fclose(fp);
                st->shard.failed = 1;
                return -1;
            }
            meta_bytes = (size_t)mn;
        }
    }

    st->shard.fp = fp;
    st->shard.bytes = meta_bytes;
    st->shard.total_bytes += meta_bytes;
    st->shard.segment_index = seg_idx;
    st->shard.segments_opened++;
    snprintf(st->shard.current_path, sizeof(st->shard.current_path), "%s", path);
    return 0;
}

static int shard_open(KrState *st, const char *initial_path, const char *meta_prefix) {
    st->shard.fp = NULL;
    st->shard.bytes = 0;
    st->shard.total_bytes = 0;
    st->shard.segment_index = 0;
    st->shard.segments_opened = 0;
    st->shard.records = 0;
    st->shard.dropped = 0;
    st->shard.failed = 0;
    st->shard.limit_hit = 0;

    size_t plen = strlen(initial_path);
    if (plen > 6 && strcmp(initial_path + plen - 6, ".jsonl") == 0) {
        size_t blen = plen - 6;
        if (blen >= sizeof(st->shard.base_path)) return -1;
        memcpy(st->shard.base_path, initial_path, blen);
        st->shard.base_path[blen] = '\0';
    } else {
        if (plen >= sizeof(st->shard.base_path)) return -1;
        memcpy(st->shard.base_path, initial_path, plen + 1);
    }

    if (meta_prefix && meta_prefix[0]) {
        snprintf(st->shard.meta_prefix, sizeof(st->shard.meta_prefix), "%s", meta_prefix);
    } else {
        st->shard.meta_prefix[0] = '\0';
    }
    return shard_open_segment(st, 0, NULL);
}

static void shard_close(KrState *st) {
    if (st->shard.fp) {
        fflush(st->shard.fp);
        fclose(st->shard.fp);
        st->shard.fp = NULL;
    }
}

static int shard_rollover(KrState *st) {
    uint32_t next_idx = st->shard.segment_index + 1;
    if (next_idx > SHARD_MAX_SEGMENTS) {
        log_msg("shard max segment count reached (%u), ending session", SHARD_MAX_SEGMENTS);
        st->shard.limit_hit = 1;
        st->shard.failed = 1;
        return -1;
    }
    char prev_name[256];
    const char *base = strrchr(st->shard.current_path, '/');
    base = base ? (base + 1) : st->shard.current_path;
    snprintf(prev_name, sizeof(prev_name), "%.255s", base);

    shard_close(st);
    if (shard_open_segment(st, next_idx, prev_name) != 0) {
        return -1;
    }
    log_msg("shard rollover: seg=%u path=%s total_bytes=%zu",
            next_idx, st->shard.current_path, st->shard.total_bytes);
    return 0;
}

static void shard_write_line(KrState *st, const char *line, size_t len, int is_meta) {
    /* Push live state ticks directly over AF_UNIX SOCK_DGRAM (zero disk wait)
     * BEFORE disk shard checks so live bots never stall on disk I/O. */
    if (!is_meta && st->live_fd >= 0 && st->shard_match_id[0] && len > 0 && len < 60000) {
        char hdr[136];
        size_t id_len = strlen(st->shard_match_id);
        if (id_len + 1 <= sizeof(hdr)) {
            memcpy(hdr, st->shard_match_id, id_len);
            hdr[id_len] = '\n';
            struct iovec iov[2];
            iov[0].iov_base = hdr;
            iov[0].iov_len = id_len + 1;
            iov[1].iov_base = (void *)line;
            iov[1].iov_len = len;
            struct msghdr msg;
            memset(&msg, 0, sizeof(msg));
            msg.msg_name = &st->live_addr;
            msg.msg_namelen = (socklen_t)sizeof(st->live_addr);
            msg.msg_iov = iov;
            msg.msg_iovlen = 2;
            (void)sendmsg(st->live_fd, &msg, MSG_DONTWAIT);
        }
    }
    if (!st->shard.fp || st->shard.failed) {
        st->shard.dropped++;
        return;
    }
    size_t seg_cap = st->shard.seg_max_bytes ? st->shard.seg_max_bytes : SHARD_SEGMENT_MAX_BYTES;
    size_t total_cap =
        st->shard.total_max_bytes ? st->shard.total_max_bytes : SHARD_MAX_TOTAL_SESSION_BYTES;
    if (st->shard.total_bytes + len > total_cap) {
        log_msg("shard total session limit reached (%zu + %zu > %zu bytes), ending session",
                st->shard.total_bytes, len, total_cap);
        st->shard.limit_hit = 1;
        st->shard.failed = 1;
        st->shard.dropped++;
        return;
    }
    if (st->shard.bytes > 0 && st->shard.bytes + len > seg_cap) {
        if (shard_rollover(st) != 0) {
            st->shard.dropped++;
            return;
        }
        if (st->shard.total_bytes + len > total_cap) {
            log_msg("shard total session limit reached after rollover (%zu + %zu > %zu bytes)",
                    st->shard.total_bytes, len, total_cap);
            st->shard.limit_hit = 1;
            st->shard.failed = 1;
            st->shard.dropped++;
            return;
        }
    }
    if (fwrite(line, 1, len, st->shard.fp) != len) {
        st->shard.failed = 1;
        st->shard.dropped++;
        return;
    }
    st->shard.bytes += len;
    st->shard.total_bytes += len;
    st->shard.records++;
}

static Peer *peer_by_sid(KrState *st, int32_t sid) {
    for (int i = 0; i < st->peer_count; i++) {
        if (st->peers[i].sid == sid) return &st->peers[i];
    }
    if (st->peer_count >= MAX_PEERS) return NULL;
    Peer *p = &st->peers[st->peer_count++];
    memset(p, 0, sizeof(*p));
    p->sid = sid;
    p->hp = 100;
    p->max_hp = 100;
    return p;
}

static Peer *self_peer(KrState *st) {
    if (st->self_sid < 0) return NULL;
    if (st->self_peer_idx >= 0 && st->self_peer_idx < st->peer_count &&
        st->peers[st->self_peer_idx].sid == st->self_sid) {
        return &st->peers[st->self_peer_idx];
    }
    for (int i = 0; i < st->peer_count; i++) {
        if (st->peers[i].sid == st->self_sid) {
            st->self_peer_idx = i;
            return &st->peers[i];
        }
    }
    st->self_peer_idx = -1;
    return NULL;
}

/* Push one peer into the policy core's peer table (when c/kn_policy.c is
 * linked in). Silently does nothing in the standalone build. */
static void policy_feed_peer(KrState *st, const Peer *p) {
#ifdef KN_HAVE_POLICY_HDR
    kn_policy_peer_t pp;
    memset(&pp, 0, sizeof(pp));
    pp.sid = p->sid;
    snprintf(pp.socket_id, sizeof(pp.socket_id), "%s", p->socket_id);
    pp.x = p->x;
    pp.y = p->y;
    pp.z = p->z;
    pp.vx = p->vx;
    pp.vy = p->vy;
    pp.vz = p->vz;
    pp.yaw = p->yaw;
    pp.pitch = p->pitch;
    pp.hp = (double)p->hp;
    pp.max_hp = (double)p->max_hp;
    pp.weapon = p->weapon;
    pp.on_ground = p->on_ground;
    pp.crouching = (p->crouch > 0.5) ? 1 : 0;
    pp.alive = p->hp > 0;
    pp.is_self = (st->self_sid >= 0 && p->sid == st->self_sid);
    pp.seen = p->seen;
    pp.team = p->team;
    kn_policy_update_peer(&pp);
#else
    (void)st;
    (void)p;
#endif
}

static void note_peer_addr(KrState *st, const char *addr) {
    if (!addr || !*addr) return;
    for (int i = 0; i < st->peer_addr_count; i++) {
        if (strcmp(st->peer_addrs[i], addr) == 0) return;
    }
    if (st->peer_addr_count < MAX_PEERS) {
        snprintf(st->peer_addrs[st->peer_addr_count++], sizeof(st->peer_addrs[0]), "%s", addr);
    }
}

/* ------------------------------------------------------------------ */
/* Policy seam                                                         */
/* ------------------------------------------------------------------ */

/* The decision half lives in c/kn_policy.c (owned by @bots-into-lobby) and
 * talks to the shared Rust core (crates/kr_bot_core). It is an OPTIONAL
 * dependency: kn_krunker links and runs standalone when it is absent, and
 * drives the bot when it is present.
 *
 * The weak default below is only a fallback for the standalone build. When
 * c/kn_policy.c is linked in, the strong definition wins and this one is
 * discarded by the linker. */
__attribute__((weak)) int kn_policy_input(double dt_ms, double *out_pitch_milli,
                                          double *out_yaw_milli, int *out_move_dir,
                                          int *out_shoot, int *out_reload) {
    (void)dt_ms;
    (void)out_pitch_milli;
    (void)out_yaw_milli;
    if (out_move_dir) *out_move_dir = -1;
    if (out_shoot) *out_shoot = 0;
    if (out_reload) *out_reload = 0;
    return -1; /* not ready */
}

__attribute__((weak)) int kn_policy_last_jump(void) { return 0; }
__attribute__((weak)) int kn_policy_last_crouch(void) { return 0; }
__attribute__((weak)) int kn_policy_last_ads(void) { return 0; }
__attribute__((weak)) void kn_policy_squad_on_death(int32_t victim_sid, int32_t killer_sid) {
    (void)victim_sid;
    (void)killer_sid;
}
__attribute__((weak)) int kn_policy_last_role(void) { return 0; }
__attribute__((weak)) int kn_policy_last_behaviour(void) { return 0; }
__attribute__((weak)) int32_t kn_policy_last_focus_sid(void) { return -1; }

/* Optional peer-table feed for the policy. Returns 0 on success.
 * The struct layout comes from c/kn_policy.h when that header is present. */
#ifdef KN_HAVE_POLICY_HDR
__attribute__((weak)) int kn_policy_update_peer(const kn_policy_peer_t *peer) {
    (void)peer;
    return -1;
}

__attribute__((weak)) void kn_policy_set_self_sid(int32_t sid) {
    (void)sid;
}

__attribute__((weak)) int kn_policy_init(const char *weights_path) {
    (void)weights_path;
    return -1;
}

__attribute__((weak)) void kn_policy_shutdown(void) {}

__attribute__((weak)) int kn_policy_ready(void) {
    return 0;
}

__attribute__((weak)) void kn_policy_reset_peers(void) {}

__attribute__((weak)) int kn_policy_set_map_index(int map_index) {
    (void)map_index;
    return -1;
}

__attribute__((weak)) void kn_policy_step_dead_reckon(double *x, double *y, double *z,
                                                      double *vx, double *vy, double *vz,
                                                      int *on_ground, double dt_s) {
    (void)x;
    (void)y;
    (void)z;
    (void)vx;
    (void)vy;
    (void)vz;
    (void)on_ground;
    (void)dt_s;
}
#endif /* KN_HAVE_POLICY_HDR */

__attribute__((weak)) void kn_policy_step_client_pred(double *x, double *y, double *z,
                                                      double *vx, double *vy, double *vz,
                                                      int *on_ground, double yaw, int move_dir,
                                                      int jump, int crouch, double dt_s) {
    (void)yaw;
    (void)move_dir;
    (void)jump;
    (void)crouch;
#ifdef KN_HAVE_POLICY_HDR
    kn_policy_step_dead_reckon(x, y, z, vx, vy, vz, on_ground, dt_s);
#else
    (void)x;
    (void)y;
    (void)z;
    (void)vx;
    (void)vy;
    (void)vz;
    (void)on_ground;
    (void)dt_s;
#endif
}

/* Official Krunker map stems (0..46), matching KrunkNative/assets/maps/official/
 * and kr-assets/src/map_loader.rs OFFICIAL_MAPS. */
static const char *official_map_stem_for_index(int idx) {
    static const char *const k_stems[47] = {
        "00_burg",             "01_littletown",       "02_sandstorm",
        "03_subzero",          "04_undergrowth",      "05_shipment",
        "06_freight",          "07_lostworld",        "08_citadel",
        "09_oasis",            "10_kanji",            "11_industry",
        "12_lumber",           "13_evacuation",       "14_site",
        "15_skytemple",        "16_lagoon",           "17_bureau",
        "18_tortuga",          "19_tropicano",        "20_krunk_plaza",
        "21_arena",            "22_habitat",          "23_atomic",
        "24_old_burg",         "25_throwback",        "26_stockade",
        "27_facility",         "28_clockwork",        "29_laboratory",
        "30_shipyard",         "31_soul_sanctum",     "32_bazaar",
        "33_erupt",            "34_hq",               "35_khepri",
        "36_lush",             "37_vivo",             "38_slide_moonlight",
        "39_eterno_simulator", "40_stalk_factory",    "41_eterno_jump",
        "42_frontier",         "43_bastion",          "44_piazza",
        "45_barnyard",         "46_candy_heist",
    };
    if (idx >= 0 && idx < 47) return k_stems[idx];
    return NULL;
}

static void set_state_map(KrState *st, int map_idx, const char *wire_name) {
    st->map_index = map_idx;
    st->map_index_seen = 1;
    if (wire_name && wire_name[0] && strcmp(wire_name, "unknown") != 0) {
        snprintf(st->map_name, sizeof(st->map_name), "%s", wire_name);
    } else {
        const char *stem = official_map_stem_for_index(map_idx);
        if (stem) {
            snprintf(st->map_name, sizeof(st->map_name), "%s", stem);
        } else {
            snprintf(st->map_name, sizeof(st->map_name), "map_%d", map_idx);
        }
    }
#ifdef KN_HAVE_POLICY_HDR
    kn_policy_set_map_index(map_idx);
#endif
}

/* ------------------------------------------------------------------ */
/* C2S encoding                                                        */
/* ------------------------------------------------------------------ */

static void ah_next(KrState *st, const char *wire, uint8_t out[2]) {
    if (strcmp(wire, AHNUM_EXEMPT_WIRE) != 0) {
        st->ah_num = (uint8_t)(st->ah_num + AHNUM_STEP);
    }
    out[0] = (uint8_t)((st->ah_num >> 4) & 0x0f);
    out[1] = (uint8_t)(st->ah_num & 0x0f);
}

/* Encodes a C2S frame: MessagePack array ["wire", args...] + 2-byte ahNum trailer. */
/* Send an already encoded msgpack frame (the ["en", ...] array) on the wire.
 * The ahNum trailer is appended here, exactly like c2s_send does. */
static int c2s_send_raw(KrState *st, Transport *t, const char *wire, const uint8_t *buf, size_t len) {
    if (len == 0) return -1;
    uint8_t trailer[2];
    ah_next(st, wire, trailer);
    MpBuf *bp = &st->c2s_buf;
    if (buf == bp->buf && bp->buf && len == bp->len) {
        /* Caller already encoded into st->c2s_buf; append trailer in place. */
        mp_put(bp, trailer, 2);
    } else {
        if (!bp->buf) {
            mp_buf_init(bp, (len + 8 > 256) ? (len + 8) : 256);
        } else {
            bp->len = 0;
            bp->failed = 0;
        }
        mp_put(bp, buf, len);
        mp_put(bp, trailer, 2);
    }
    if (bp->failed) return -1;
    int rc = ws_send_binary(t, bp->buf, bp->len);
    if (g_ah_trace < 0) g_ah_trace = (getenv("KN_AH_TRACE") != NULL) ? 1 : 0;
    if (g_ah_trace) {
        log_msg("AHTRAIL wire=%-4s trailer=%02x%02x", wire, trailer[0], trailer[1]);
    }
    if (rc == 0) st->c2s_total++;
    return rc;
}

static int c2s_send(KrState *st, Transport *t, const char *wire, const MpValue *args, size_t nargs) {
    if (!st->c2s_buf.buf) {
        mp_buf_init(&st->c2s_buf, 256);
    } else {
        st->c2s_buf.len = 0;
        st->c2s_buf.failed = 0;
    }
    MpBuf *bp = &st->c2s_buf;
    if (bp->failed) return -1;
    /* Build the array header then items. */
    size_t total = nargs + 1;
    if (total <= 15) {
        mp_put_u8(bp, (uint8_t)(0x90 | total));
    } else {
        mp_put_u8(bp, 0xdc);
        mp_put_be16(bp, (uint16_t)total);
    }
    MpValue w;
    memset(&w, 0, sizeof(w));
    w.kind = MP_STR;
    w.v.s.p = wire;
    w.v.s.len = strlen(wire);
    mp_encode_value(bp, &w);
    for (size_t i = 0; i < nargs; i++) mp_encode_value(bp, &args[i]);
    uint8_t trailer[2];
    ah_next(st, wire, trailer);
    mp_put(bp, trailer, 2);
    if (bp->failed) return -1;
    int rc = ws_send_binary(t, bp->buf, bp->len);
    if (rc == 0) st->c2s_total++;
    return rc;
}

static int c2s_send_simple(KrState *st, Transport *t, const char *wire) {
    /* AHTRAIL is emitted in c2s_send; this wrapper exists for the one-arg
     * frames, so trace here too. */
    return c2s_send(st, t, wire, NULL, 0);
}

/* C2S "sb" (speech bubble) carrying the welcome handshake.
 *
 * The shipped client sends ["sb", "welc", username_or_null] upon receiving a
 * TRUTHY S2C ["ready", 1]. See crates/kr-connect/src/wire.rs:69
 * encode_c2s_welcome and crates/kr-connect/tests/wire_dup.rs:29, where the
 * guest form encodes as 93a27362a477656c63c0 and the named form as
 * 93a27362a477656c63a6<name>.
 *
 * This is the ONLY place the player name travels. The 35 element enter array
 * has no name field, so without this packet the name is never sent. */
__attribute__((unused)) static int c2s_send_welcome(KrState *st, Transport *t, const char *name) {
    MpValue args[3];
    memset(args, 0, sizeof(args));
    args[0].kind = MP_STR;
    args[0].v.s.p = "welc";
    args[0].v.s.len = 4;
    if (name && name[0]) {
        args[1].kind = MP_STR;
        args[1].v.s.p = name;
        args[1].v.s.len = strlen(name);
    } else {
        args[1].kind = MP_NIL;
    }
    return c2s_send(st, t, "sb", args, 2);
}

/* C2S "en" (enter game): compact flat form
 * ["en", class_index, team_or_nil, spectate, password_or_nil, name] */
/* C2S "en" (ENTER_GAME).
 *
 * The public krunker.io matchmaker REJECTS the compact flat form
 * ["en", class, nil, false, nil, name] with S2C "fe" (FAILED_TO_ENTER).
 * It expects the SHIPPED 35-element enter array from krunker_link.c:3391
 * (send_enter) plus the shared/src/net.c ENT defaults, followed by the 11
 * client flags. Proven by @bots-into-lobby against a real public lobby.
 *
 * Element layout (index: meaning, guest default):
 *   0  classIndex        0
 *   1  spray             2482
 *   2  skins             [-1, -1]
 *   3  hat               -1
 *   4  body              -1
 *   5  secondary         2
 *   6  spectate          0
 *   7  chall             0
 *   8  teamPick          0
 *   9  melee             -1
 *  10  skinCol           -1
 *  11  lagComp           1
 *  12  attach            0
 *  13  pcStat            -1
 *  14  dye               -1
 *  15  shoe              -1
 *  16  waist             -1
 *  17  hairCol           -1
 *  18  chatCol           -1
 *  19  anonMode          0
 *  20  face              -1
 *  21  pet               -1
 *  22  verifiedBadge     0
 *  23  premiumBadge      0
 *  24  customBadge       0
 *  25  wrist             -1
 *  26  streak            [-1, -1, 0]
 *  27  charms            [null, -1]
 *  28  back              -1
 *  29  head              -1
 *  30  playerCard        -1
 *  31  rankBadge         0
 *  32  title             -1
 *  33  name              the player name
 *  34  password          nil
 */
/* Build the ENTER_GAME payload ("en") into a msgpack buffer.
 *
 * The public lobby answers "fe" (FAILED_TO_ENTER) when the payload shape is
 * wrong, and the only way to prove our bytes match the shipped client is to
 * print the same frame from both sides. This fills `out` with the msgpack
 * bytes of ["en", <35 element array>, 11 client flags] and returns the byte
 * count, or -1 on failure. */
static int build_enter_payload(MpBuf *out, int class_index, const char *name) {
    enum { ENT_ELEMS = 35 };
    MpValue a[ENT_ELEMS];
    memset(a, 0, sizeof(a));
    for (int i = 0; i < ENT_ELEMS; i++) a[i].kind = MP_INT;

    a[0].kind = MP_INT;
    a[0].v.i = class_index;
    a[1].kind = MP_INT;
    a[1].v.i = 2482; /* spray */
    /* a[2] skins = [-1, -1] */
    /* Build the small nested arrays explicitly. */
    MpValue skins[2];
    MpValue charms[2];
    memset(skins, 0, sizeof(skins));
    memset(charms, 0, sizeof(charms));
    for (int i = 0; i < 2; i++) {
        skins[i].kind = MP_INT;
        skins[i].v.i = -1;
    }
    charms[0].kind = MP_NIL;
    charms[1].kind = MP_INT;
    charms[1].v.i = -1;

    a[2].kind = MP_ARRAY;
    a[2].v.arr.count = 2;
    a[2].v.arr.stride = sizeof(MpValue);
    a[2].v.arr.items = (const uint8_t *)skins;
    a[3].v.i = -1;  /* hatIndex */
    a[4].v.i = -1;  /* bodyIndex */
    a[5].v.i = 2;   /* secondary */
    a[6].v.i = 0;   /* spectate */
    a[7].v.i = 0;   /* chall */
    a[8].v.i = 0;   /* teamPick */
    a[9].v.i = -1;  /* melee */
    a[10].v.i = -1; /* skinCol */
    a[11].v.i = 1;  /* lagComp */
    a[12].v.i = 0;  /* attach */
    a[13].v.i = -1; /* pcStat */
    a[14].v.i = -1; /* dye */
    a[15].v.i = -1; /* shoe */
    a[16].v.i = -1; /* waist */
    a[17].v.i = -1; /* hairCol */
    a[18].v.i = -1; /* chatCol */
    a[19].v.i = 0;  /* anonMode */
    a[20].v.i = -1; /* face */
    a[21].v.i = -1; /* pet */
    a[22].v.i = 1;  /* verifiedBadge */
    a[23].v.i = 1;  /* premiumBadge */
    a[24].v.i = 1;  /* customBadge */
    a[25].v.i = -1; /* wrist */
    /* Indices 26..34 follow the shipped client layout in
     * crates/kr-app/src/live_join.rs:135 build_enter_game_args, which is the
     * authoritative 35 element enter array:
     *   26 streakIndex1  27 streakIndex2  28 streakIndex3   (SCALARS)
     *   29 charms        (ARRAY of 2)
     *   30 backIndex     31 headIndex     32 playerCardIndex
     *   33 rankBadge     34 titleIndex
     * The streaks are THREE separate scalars, not one nested array. The
     * enter array carries NO player name and NO trailing nil: the name is
     * transmitted in the separate C2S ["sb", "welc", name] packet, see
     * crates/kr-connect/src/wire.rs:69 encode_c2s_welcome.
     * The old layout nested the streaks at 26 and the charms at 27, which
     * shifted every later field by one and put a name string where
     * titleIndex belongs. The lobby answered "fe" (FAILED_TO_ENTER). */
    a[26].v.i = -1; /* streakIndex1 */
    a[27].v.i = -1; /* streakIndex2 */
    a[28].v.i = 0;  /* streakIndex3 */
    a[29].kind = MP_ARRAY;
    a[29].v.arr.count = 2;
    a[29].v.arr.stride = sizeof(MpValue);
    a[29].v.arr.items = (const uint8_t *)charms;
    a[30].v.i = -1; /* backIndex */
    a[31].v.i = -1; /* headIndex */
    a[32].v.i = -1; /* playerCardIndex */
    a[33].v.i = 1;  /* rankBadge */
    a[34].v.i = -1; /* titleIndex */
    (void)name;

    /* The public lobby expects the 35-element enter array as ONE NESTED
     * array argument, followed by the shared/src/net.c client flags: two
     * constants (16, 18), four tamper flags, the createDate override, the
     * ssjunkerconfig override, the windows[11].header value, the
     * chonkercheats flag and one more.
     *
     * Sending the 35 values FLAT (not wrapped) makes the lobby answer "fe"
     * and it never sends ADD_PLAYERS, so we never learn our own sid and the
     * shard stays empty. Verified by diffing the msgpack bytes against the
     * shipped client: the enter array must be element 0 of the args array. */
    enum { EN_FLAGS = 11, EN_ARGS = 1 + EN_FLAGS };
    MpValue full[EN_ARGS];
    memset(full, 0, sizeof(full));

    /* full[0] = the nested 35-element enter array. */
    full[0].kind = MP_ARRAY;
    full[0].v.arr.count = ENT_ELEMS;
    full[0].v.arr.stride = sizeof(MpValue);
    full[0].v.arr.items = (const uint8_t *)a;

    /* full[1] = constant 16, full[2] = constant 18. */
    full[1].kind = MP_INT;
    full[1].v.i = 16;
    full[2].kind = MP_INT;
    full[2].v.i = 18;
    /* full[3..6] = the four tamper flags. */
    for (int i = 3; i <= 6; i++) {
        full[i].kind = MP_BOOL;
        full[i].v.b = 0;
    }
    /* full[7] = Object.prototype.createDate */
    full[7].kind = MP_BOOL;
    full[7].v.b = 0;
    /* full[8] = localStorage ssjunkerconfig */
    full[8].kind = MP_BOOL;
    full[8].v.b = 0;
    /* full[9] = windows[11].header */
    full[9].kind = MP_NIL;
    /* full[10] = window.chonkercheats */
    full[10].kind = MP_BOOL;
    full[10].v.b = 0;

    /* Encode ["en", <35 element array>, 11 flags] into `out`. */
    size_t total = EN_ARGS + 1;
    if (total <= 15) {
        mp_put_u8(out, (uint8_t)(0x90 | total));
    } else {
        mp_put_u8(out, 0xdc);
        mp_put_be16(out, (uint16_t)total);
    }
    MpValue wn;
    memset(&wn, 0, sizeof(wn));
    wn.kind = MP_STR;
    wn.v.s.p = "en";
    wn.v.s.len = 2;
    mp_encode_value(out, &wn);
    for (size_t i = 0; i < EN_ARGS; i++) mp_encode_value(out, &full[i]);
    return (int)out->len;
}

/* Send the ENTER_GAME payload on the wire. */
static int c2s_send_enter(KrState *st, Transport *t, int class_index, const char *name) {
    MpBuf *tb = &st->c2s_buf;
    if (!tb->buf) {
        mp_buf_init(tb, 512);
    } else {
        tb->len = 0;
        tb->failed = 0;
    }
    int n = build_enter_payload(tb, class_index, name);
    if (n < 0 || tb->failed) return -1;
    if (getenv("KN_TRACE_EN")) {
        /* Dump the msgpack bytes of the enter payload so they can be diffed
         * byte for byte against the shipped client. */
        fprintf(stderr, "EN_BYTES ");
        for (size_t i = 0; i < tb->len; i++) fprintf(stderr, "%02x", tb->buf[i]);
        fprintf(stderr, "\n");
    }
    return c2s_send_raw(st, t, "en", tb->buf, tb->len);
}

/* C2S "q" (input window), shipped Format A:
 * ["q", resync, firstIsn, dts, dtLen, angles, changes]
 * dts is the concatenated equal-width delta string ("5050" with dtLen=2),
 * angles is [pitch_milli, yaw_milli] (milliradians),
 * changes is the sparse map {"<frame>-<field>": value}. */
static int c2s_send_input(KrState *st, Transport *t, uint32_t seq, double dt_ms,
                           double pitch_milli, double yaw_milli, int move_dir, int shoot,
                           int ads, int jump, int reload, int crouch, int swap_weap) {
    double eff_dt = dt_ms + st->input_dt_accum;
    int dt_i = (int)llround(eff_dt);
    if (dt_i < 1) dt_i = 1;
    st->input_dt_accum = eff_dt - (double)dt_i;
    st->last_sent_shoot = shoot ? 1 : 0;
    st->last_sent_ads = ads ? 1 : 0;
    if (st->last_sent_ads) st->ads_ticks++;
    st->last_sent_reload = reload ? 1 : 0;
    char dts[32];
    snprintf(dts, sizeof(dts), "%d", dt_i);
    size_t dts_len = strlen(dts);

    MpValue angles[2];
    memset(angles, 0, sizeof(angles));
    angles[0].kind = MP_INT;
    angles[0].v.i = (int64_t)llround(pitch_milli);
    angles[1].kind = MP_INT;
    angles[1].v.i = (int64_t)llround(yaw_milli);

    /* changes map: frame 0 emits all 11 fields 4..14 as integers, matching
     * crates/kr-connect/src/wire.rs:368-383 (MP_MAP takes 2*nch key/val slots):
     *   4 = move_dir, 5 = shoot, 6 = ads, 7 = jump, 8 = reload, 9 = crouch,
     *   10 = scroll, 11 = weapon_swap, 12 = slowdown, 13 = reset, 14 = interact */
    static const struct {
        const char *p;
        size_t len;
    } keys[11] = {
        {"0-4", 3},  {"0-5", 3},  {"0-6", 3},  {"0-7", 3},  {"0-8", 3},  {"0-9", 3},
        {"0-10", 4}, {"0-11", 4}, {"0-12", 4}, {"0-13", 4}, {"0-14", 4},
    };
    const int64_t vals[11] = {move_dir,
                              shoot ? 1 : 0,
                              ads ? 1 : 0,
                              jump ? 1 : 0,
                              reload ? 1 : 0,
                              crouch ? 1 : 0,
                              0,
                              swap_weap ? 1 : 0,
                              0,
                              0,
                              0};
    MpValue changes[22];
    memset(changes, 0, sizeof(changes));
    size_t nch = 11;
    for (size_t i = 0; i < nch; i++) {
        changes[2 * i].kind = MP_STR;
        changes[2 * i].v.s.p = keys[i].p;
        changes[2 * i].v.s.len = keys[i].len;
        changes[2 * i + 1].kind = MP_INT;
        changes[2 * i + 1].v.i = vals[i];
    }

    MpValue args[6];
    memset(args, 0, sizeof(args));
    int resync = st->need_resync ? 1 : 0;
    st->need_resync = 0;
    args[0].kind = MP_INT;
    args[0].v.i = resync; /* resync */
    args[1].kind = MP_UINT;
    args[1].v.u = seq;
    args[2].kind = MP_STR;
    args[2].v.s.p = dts;
    args[2].v.s.len = dts_len;
    args[3].kind = MP_INT;
    args[3].v.i = (int64_t)dts_len;
    args[4].kind = MP_ARRAY;
    args[4].v.arr.count = 2;
    args[4].v.arr.stride = sizeof(MpValue);
    args[4].v.arr.items = (const uint8_t *)angles;
    args[5].kind = MP_MAP;
    args[5].v.arr.count = nch;
    args[5].v.arr.stride = sizeof(MpValue);
    args[5].v.arr.items = (const uint8_t *)changes;
    return c2s_send(st, t, "q", args, 6);
}

/* ------------------------------------------------------------------ */
/* Remote control UNIX SOCK_DGRAM socket + C2S chat                    */
/* ------------------------------------------------------------------ */

#define CTRL_SOCK_DIR "/var/lib/krunkbots/ctrl"
#define CTRL_WATCHDOG_S 4.0
#define CTRL_CHAT_MAX 70
#define KN_PI 3.14159265358979323846
#define KN_HALF_PI 1.57079632679489661923

static size_t ctrl_sanitize_chat(const char *raw, char *out, size_t out_cap) {
    if (!raw || !out || out_cap == 0) return 0;
    size_t max_len = out_cap - 1;
    if (max_len > CTRL_CHAT_MAX) max_len = CTRL_CHAT_MAX;
    const unsigned char *p = (const unsigned char *)raw;
    while (*p == ' ' || *p == '\t' || *p == '\r' || *p == '\n') p++;
    size_t n = 0;
    while (*p && n < max_len) {
        unsigned char c = *p++;
        if (c >= 0x20 && c <= 0x7e) {
            out[n++] = (char)c;
        }
    }
    while (n > 0 && out[n - 1] == ' ') n--;
    out[n] = '\0';
    return n;
}

/* C2S "ct" (KrunkNative v10 chat format): ["ct", channel, text]
 * channel 0 = global chat, channel 1 = team chat. */
static int c2s_send_chat(KrState *st, Transport *t, const char *raw_msg) {
    char clean[CTRL_CHAT_MAX + 1];
    size_t n = ctrl_sanitize_chat(raw_msg, clean, sizeof(clean));
    if (n == 0) return 0;
    if (!t) return 0;
    /* Krunker C2S CHAT_MESSAGE is ["ct", message_str] (1 arg, NOT [0, message]). */
    MpValue args[1];
    memset(args, 0, sizeof(args));
    args[0].kind = MP_STR;
    args[0].v.s.p = clean;
    args[0].v.s.len = n;
    return c2s_send(st, t, "ct", args, 1);
}

static void ctrl_sock_open(KrState *st) {
    st->ctrl_fd = -1;
    st->ctrl_sock_path[0] = '\0';
    const char *dir = getenv("KR_CTRL_DIR");
    if (!dir || !dir[0]) dir = CTRL_SOCK_DIR;
    if (mkdir(dir, 0770) != 0 && errno != EEXIST) {
        log_msg("ctrl: mkdir(%s) failed: %s", dir, strerror(errno));
        return;
    }
    int pn = snprintf(st->ctrl_sock_path, sizeof(st->ctrl_sock_path), "%s/p%ld.sock", dir,
                      (long)getpid());
    if (pn <= 0 || (size_t)pn >= sizeof(st->ctrl_sock_path)) {
        st->ctrl_sock_path[0] = '\0';
        return;
    }
    unlink(st->ctrl_sock_path);
    int fd = socket(AF_UNIX, SOCK_DGRAM, 0);
    if (fd < 0) {
        log_msg("ctrl: socket(AF_UNIX, SOCK_DGRAM) failed: %s", strerror(errno));
        st->ctrl_sock_path[0] = '\0';
        return;
    }
    int flags = fcntl(fd, F_GETFL, 0);
    if (flags >= 0) fcntl(fd, F_SETFL, flags | O_NONBLOCK);
    int fdflags = fcntl(fd, F_GETFD, 0);
    if (fdflags >= 0) fcntl(fd, F_SETFD, fdflags | FD_CLOEXEC);

    struct sockaddr_un sun;
    memset(&sun, 0, sizeof(sun));
    sun.sun_family = AF_UNIX;
    if (strlen(st->ctrl_sock_path) >= sizeof(sun.sun_path)) {
        close(fd);
        st->ctrl_sock_path[0] = '\0';
        return;
    }
    memcpy(sun.sun_path, st->ctrl_sock_path, strlen(st->ctrl_sock_path) + 1);
    if (bind(fd, (struct sockaddr *)&sun, sizeof(sun)) != 0) {
        log_msg("ctrl: bind(%s) failed: %s", st->ctrl_sock_path, strerror(errno));
        close(fd);
        st->ctrl_sock_path[0] = '\0';
        return;
    }
    chmod(st->ctrl_sock_path, 0660);
    st->ctrl_fd = fd;
    log_msg("ctrl: listening on %s", st->ctrl_sock_path);
}

static void ctrl_sock_close(KrState *st) {
    if (st->ctrl_fd >= 0) {
        close(st->ctrl_fd);
        st->ctrl_fd = -1;
    }
    if (st->ctrl_sock_path[0]) {
        unlink(st->ctrl_sock_path);
        st->ctrl_sock_path[0] = '\0';
    }
}

static void ctrl_seed_angles(KrState *st) {
    Peer *self = self_peer(st);
    if (self && self->seen) {
        st->manual_yaw = isfinite(self->yaw) ? self->yaw : 0.0;
        st->manual_pitch = isfinite(self->pitch) ? self->pitch : 0.0;
        if (st->manual_pitch > KN_HALF_PI) st->manual_pitch = KN_HALF_PI;
        if (st->manual_pitch < -KN_HALF_PI) st->manual_pitch = -KN_HALF_PI;
    } else {
        st->manual_yaw = 0.0;
        st->manual_pitch = 0.0;
    }
    st->manual_yaw_init = 1;
}

static void ctrl_check_watchdog(KrState *st, double now) {
    if (st->manual_control == 1 && (now - st->manual_last_mono) > CTRL_WATCHDOG_S) {
        st->manual_control = 0;
        st->manual_yaw_init = 0;
        st->manual_move_dir = -1;
        st->manual_jump = 0;
        st->manual_crouch = 0;
        st->manual_shoot = 0;
        st->manual_ads = 0;
        st->manual_reload = 0;
        log_msg("ctrl watchdog: manual control expired (>%.1fs), resuming AI", CTRL_WATCHDOG_S);
    }
}

static void ctrl_handle_cmd(KrState *st, Transport *t, const char *raw, size_t len) {
    if (!raw || len == 0) return;
    char buf[512];
    size_t n = len < sizeof(buf) - 1 ? len : sizeof(buf) - 1;
    memcpy(buf, raw, n);
    buf[n] = '\0';
    while (n > 0 && (buf[n - 1] == '\r' || buf[n - 1] == '\n' || buf[n - 1] == ' ')) {
        buf[--n] = '\0';
    }
    if (n == 0) return;

    double now = now_monotonic();
    if (strncmp(buf, "TAKEOVER ", 9) == 0) {
        int val = atoi(buf + 9);
        if (val != 0) {
            if (!st->manual_control) ctrl_seed_angles(st);
            st->manual_control = 1;
            st->manual_last_mono = now;
            st->manual_move_dir = -1;
            st->manual_jump = 0;
            st->manual_crouch = 0;
            st->manual_shoot = 0;
            st->manual_ads = 0;
            st->manual_reload = 0;
            log_msg("ctrl: manual takeover ENABLED (yaw=%.3f pitch=%.3f)", st->manual_yaw,
                    st->manual_pitch);
        } else {
            st->manual_control = 0;
            st->manual_last_mono = now;
            st->manual_yaw_init = 0;
            st->manual_move_dir = -1;
            st->manual_jump = 0;
            st->manual_crouch = 0;
            st->manual_shoot = 0;
            st->manual_ads = 0;
            st->manual_reload = 0;
            log_msg("ctrl: manual takeover DISABLED, resuming AI");
        }
    } else if (strncmp(buf, "INPUT ", 6) == 0) {
        long dyaw_mrad = 0, dpitch_mrad = 0;
        int move_dir = -1, jump = 0, crouch = 0, shoot = 0, ads = 0, reload = 0;
        if (sscanf(buf + 6, "%ld %ld %d %d %d %d %d %d", &dyaw_mrad, &dpitch_mrad, &move_dir,
                   &jump, &crouch, &shoot, &ads, &reload) == 8) {
            if (!st->manual_yaw_init) ctrl_seed_angles(st);
            st->manual_last_mono = now;
            if (dyaw_mrad > 1500) dyaw_mrad = 1500;
            if (dyaw_mrad < -1500) dyaw_mrad = -1500;
            if (dpitch_mrad > 1600) dpitch_mrad = 1600;
            if (dpitch_mrad < -1600) dpitch_mrad = -1600;
            st->manual_yaw += (double)dyaw_mrad / 1000.0;
            while (st->manual_yaw > KN_PI) st->manual_yaw -= 2.0 * KN_PI;
            while (st->manual_yaw < -KN_PI) st->manual_yaw += 2.0 * KN_PI;
            st->manual_pitch += (double)dpitch_mrad / 1000.0;
            if (st->manual_pitch > KN_HALF_PI) st->manual_pitch = KN_HALF_PI;
            if (st->manual_pitch < -KN_HALF_PI) st->manual_pitch = -KN_HALF_PI;
            if (move_dir < -1) move_dir = -1;
            if (move_dir > 7) move_dir = 7;
            st->manual_move_dir = move_dir;
            st->manual_jump = jump ? 1 : 0;
            st->manual_crouch = crouch ? 1 : 0;
            st->manual_shoot = shoot ? 1 : 0;
            st->manual_ads = ads ? 1 : 0;
            st->manual_reload = reload ? 1 : 0;
        }
    } else if (strncmp(buf, "CHAT ", 5) == 0) {
        int rc = c2s_send_chat(st, t, buf + 5);
        log_msg("ctrl: chat send rc=%d", rc);
    }
}

static void ctrl_drain(KrState *st, Transport *t) {
    if (st->ctrl_fd >= 0) {
        char buf[512];
        for (int i = 0; i < 64; i++) {
            ssize_t n = recv(st->ctrl_fd, buf, sizeof(buf) - 1, MSG_DONTWAIT);
            if (n < 0) {
                if (errno == EAGAIN || errno == EWOULDBLOCK || errno == EINTR) break;
                break;
            }
            if (n == 0) break;
            ctrl_handle_cmd(st, t, buf, (size_t)n);
        }
    }
    ctrl_check_watchdog(st, now_monotonic());
}

/* ------------------------------------------------------------------ */
/* S2C handling                                                        */
/* ------------------------------------------------------------------ */

/* ------------------------------------------------------------------ */
/* Capture helpers: raw frames, events, peer snapshots                */
/* ------------------------------------------------------------------ */

/* Record one raw S2C frame verbatim. The values are kept as they arrived,
 * no re-derivation, so an analyzer can reproduce any decision the shipped
 * decoder made. The frame type is the literal wire string, which means an
 * unknown frame survives into the shard by construction. */
static void capture_raw_frame(KrState *st, const char *type, const MpTree *tree,
                              const MpNode *args, size_t argc) {
    if (st->raw_count >= RAW_FRAME_MAX) return;
    RawFrame *rf = &st->raw[st->raw_count];
    memset(rf, 0, sizeof(*rf));
    snprintf(rf->type, sizeof(rf->type), "%s", type);
    rf->argc = (int)argc;
    for (size_t i = 0; i < argc && i < RAW_ARG_MAX; i++) {
        const MpNode *a = node_child(tree, args, i);
        if (!a) {
            rf->arg_kind[i] = MPV_NIL;
            continue;
        }
        switch (a->kind) {
            case MPV_INT:
            case MPV_UINT:
                rf->arg_kind[i] = MPV_INT;
                rf->arg_num[i] = (double)mp_num(a, 0);
                break;
            case MPV_F64:
                rf->arg_kind[i] = MPV_F64;
                rf->arg_num[i] = mp_num(a, 0);
                break;
            case MPV_BOOL:
                rf->arg_kind[i] = MPV_BOOL;
                rf->arg_num[i] = mp_bool(a, 0);
                break;
            case MPV_STR:
                rf->arg_kind[i] = MPV_STR;
                mp_str_copy(a, rf->arg_str[i], sizeof(rf->arg_str[i]));
                break;
            case MPV_NIL:
            default:
                rf->arg_kind[i] = MPV_NIL;
                break;
        }
    }
    st->raw_count++;
}

/* Record one capture event with the tick it happened on. */
static void capture_event(KrState *st, const char *kind, int sid, double amount,
                          const char *extra) {
    st->events_total++;
    if (st->event_count >= EVENT_MAX) return;
    CaptureEvent *ev = &st->events[st->event_count];
    memset(ev, 0, sizeof(*ev));
    ev->tick = st->tick;
    snprintf(ev->kind, sizeof(ev->kind), "%s", kind);
    ev->sid = sid;
    ev->killer_sid = -1;
    ev->victim_sid = -1;
    ev->weapon_id = -1;
    ev->amount = amount;
    if (extra) snprintf(ev->extra, sizeof(ev->extra), "%s", extra);
    st->event_count++;
}

static void json_escape_ascii(const char *src, char *dst, size_t dst_cap);

static void peer_display_name(const KrState *st, const Peer *p, int32_t sid,
                              char *dst, size_t dst_cap) {
    if (!dst || dst_cap == 0) return;
    if (sid <= 0) {
        snprintf(dst, dst_cap, "World");
        return;
    }
    if (p && p->name[0]) {
        json_escape_ascii(p->name, dst, dst_cap);
        if (dst[0]) return;
    }
    if (st && st->self_sid >= 0 && sid == st->self_sid && st->player_name[0]) {
        json_escape_ascii(st->player_name, dst, dst_cap);
        if (dst[0]) return;
    }
    snprintf(dst, dst_cap, "Guest_%d", sid);
}

static void capture_kill_event(KrState *st, int killer_sid, const char *killer_name,
                               int victim_sid, const char *victim_name, int weapon_id) {
    st->events_total++;
    if (st->event_count >= EVENT_MAX) return;
    CaptureEvent *ev = &st->events[st->event_count];
    memset(ev, 0, sizeof(*ev));
    ev->tick = st->tick;
    snprintf(ev->kind, sizeof(ev->kind), "kill");
    ev->sid = victim_sid;
    ev->killer_sid = killer_sid;
    if (killer_name) snprintf(ev->killer_name, sizeof(ev->killer_name), "%s", killer_name);
    ev->victim_sid = victim_sid;
    if (victim_name) snprintf(ev->victim_name, sizeof(ev->victim_name), "%s", victim_name);
    ev->weapon_id = weapon_id;
    st->event_count++;
}

static void json_escape_ascii(const char *src, char *dst, size_t dst_cap) {
    if (!dst || dst_cap == 0) return;
    size_t w = 0;
    if (src) {
        for (size_t i = 0; src[i] && w + 2 < dst_cap; i++) {
            unsigned char c = (unsigned char)src[i];
            if (c == '"' || c == '\\') {
                dst[w++] = '\\';
                dst[w++] = (char)c;
            } else if (c >= 0x20 && c < 0x7f) {
                dst[w++] = (char)c;
            } else if (c == '\n' || c == '\r' || c == '\t') {
                dst[w++] = ' ';
            }
        }
    }
    dst[w] = '\0';
}

static void push_chat_msg(KrState *st, const char *msg) {
    if (!st || !msg || !msg[0]) return;
    int idx = st->chat_ring_head % 8;
    json_escape_ascii(msg, st->chat_ring[idx], sizeof(st->chat_ring[idx]));
    if (!st->chat_ring[idx][0]) return;
    st->chat_ring_head = (st->chat_ring_head + 1) % 8;
    if (st->chat_ring_count < 8) st->chat_ring_count++;
}

/* Snapshot every real peer we know about, at capture rate. */
static void capture_peer_snapshot(KrState *st) {
    st->snap_count = 0;
    for (int i = 0; i < st->peer_count && st->snap_count < PEER_SNAP_MAX; i++) {
        Peer *p = &st->peers[i];
        if (p->sid < 0 || p->sid >= 10000 || !p->seen) continue;
        PeerSnapshot *sn = &st->snap[st->snap_count++];
        sn->sid = p->sid;
        sn->player_id = p->sid;
        if (p->name[0]) {
            json_escape_ascii(p->name, sn->name, sizeof(sn->name));
        } else if (st->self_sid >= 0 && p->sid == st->self_sid && st->player_name[0]) {
            json_escape_ascii(st->player_name, sn->name, sizeof(sn->name));
        } else {
            snprintf(sn->name, sizeof(sn->name), "Guest_%d", p->sid);
        }
        sn->class_index = p->class_index;
        sn->team = p->team;
        sn->score = p->score;
        sn->kills = p->kills;
        sn->deaths = p->deaths;
        sn->streak = p->streak;
        sn->ammo = p->ammo;
        sn->max_ammo = p->max_ammo;
        sn->ammo_seen = p->ammo_seen;
        sn->x = p->x;
        sn->y = p->y;
        sn->z = p->z;
        sn->vx = p->vx;
        sn->vy = p->vy;
        sn->vz = p->vz;
        sn->yaw = p->yaw;
        sn->pitch = p->pitch;
        sn->hp = (double)(p->hp >= 0 ? p->hp : 0);
        sn->max_hp = (double)(p->max_hp > 0 ? p->max_hp : 100);
        sn->weapon = p->weapon;
        sn->on_ground = p->on_ground;
        sn->crouch = p->crouch;
        sn->tick = st->tick;
    }
}

static void buf_appendf(char *buf, size_t cap, size_t *off, const char *fmt, ...) {
    if (!buf || !off || cap == 0 || *off + 1 >= cap) return;
    size_t rem = cap - *off;
    va_list ap;
    va_start(ap, fmt);
    int n = vsnprintf(buf + *off, rem, fmt, ap);
    va_end(ap);
    if (n <= 0) return;
    if ((size_t)n >= rem) {
        *off = cap - 1;
    } else {
        *off += (size_t)n;
    }
}

static void emit_state_record(KrState *st, const Peer *p, int64_t t_ms, double client_dt_ms,
                              const char *source, const char *vel_source) {
    char line[65536];
    double yaw = isfinite(p->yaw) ? p->yaw : 0.0;
    double pitch = isfinite(p->pitch) ? p->pitch : 0.0;
    double vx = isfinite(p->vx) ? p->vx : 0.0;
    double vy = isfinite(p->vy) ? p->vy : 0.0;
    double vz = isfinite(p->vz) ? p->vz : 0.0;
    double px = isfinite(p->x) ? p->x : 0.0;
    double py = isfinite(p->y) ? p->y : 0.0;
    double pz = isfinite(p->z) ? p->z : 0.0;
    int hp = p->hp >= 0 ? p->hp : 0;
    /* Refresh the peer snapshot so the row carries every peer we know. */
    capture_peer_snapshot(st);
    size_t off = 0;
    buf_appendf(
        line, sizeof(line), &off,
        "{\"ev\":\"state\",\"schema_version\":%d,\"title\":\"%s\",\"profile_id\":%d,"
        "\"match_id\":\"%s\",\"round_id\":\"%s\",\"player_id\":%d,\"uid\":%d,"
        "\"t_ms\":%lld,\"input_seq\":%llu,\"client_dt_ms\":%.2f,\"active\":1,"
        "\"pos\":[%.3f,%.3f,%.3f],\"vel\":[%.3f,%.3f,%.3f],"
        "\"yaw\":%.5f,\"pitch\":%.5f,\"hp\":%d,"
        "\"source\":\"%s\",\"vel_source\":\"%s\","
        "\"session_nonce\":\"%s\",\"dropped_samples\":%llu,"
        "\"human_proof\":{\"attested_env\":false,\"origin_verified\":false,"
        "\"crypto_verified\":false,\"attestation_kind\":\"c11_krunker_client\","
        "\"session_nonce\":\"%s\"}",
        SHARD_SCHEMA_VERSION, st->title, st->profile_id, st->match_id, st->round_id, p->sid,
        p->sid, (long long)t_ms, (unsigned long long)st->input_seq, client_dt_ms, px, py, pz, vx,
        vy, vz, yaw, pitch, hp, source, vel_source, st->session_nonce,
        (unsigned long long)st->shard.dropped, st->session_nonce);
    if (off > 0 && off < sizeof(line) - 1) {
        buf_appendf(line, sizeof(line), &off, ",\"tick\":%lld", st->tick);
        if (st->map_index_seen)
            buf_appendf(line, sizeof(line), &off, ",\"map_index\":%d", st->map_index);
        if (st->map_name[0] && strcmp(st->map_name, "unknown") != 0) {
            char esc_map[80];
            json_escape_ascii(st->map_name, esc_map, sizeof(esc_map));
            buf_appendf(line, sizeof(line), &off, ",\"map_name\":\"%s\"", esc_map);
        }
        if (st->self_sid_known && st->self_sid > 0)
            buf_appendf(line, sizeof(line), &off, ",\"self_sid\":%d", st->self_sid);
        {
            const Peer *sp = p;
            if (st->self_sid_known && st->self_sid > 0) {
                const Peer *found = self_peer(st);
                if (found && found->seen) sp = found;
            }
            buf_appendf(
                line, sizeof(line), &off,
                ",\"class_index\":%d,\"weapon\":%d,\"streak\":%d,\"score\":%d,\"kills\":%d,\"deaths\":%d",
                sp->class_index, sp->weapon, sp->streak, sp->score, sp->kills, sp->deaths);
            if (sp->ammo_seen) {
                buf_appendf(line, sizeof(line), &off, ",\"ammo\":%d,\"max_ammo\":%d", sp->ammo,
                            sp->max_ammo > 0 ? sp->max_ammo : sp->ammo);
            }
        }
        if (st->timer_text[0]) {
            char esc_timer[48];
            json_escape_ascii(st->timer_text, esc_timer, sizeof(esc_timer));
            buf_appendf(line, sizeof(line), &off, ",\"timer\":\"%s\",\"timer_ms\":%lld",
                        esc_timer, (long long)st->timer_ms);
        }
        buf_appendf(
            line, sizeof(line), &off,
            ",\"input\":{\"move_dir\":%d,\"shoot\":%d,\"ads\":%d,\"jump\":%d,"
            "\"reload\":%d,\"crouch\":%d}",
            st->last_move_dir, st->last_shoot, st->last_ads, st->last_jump,
            st->last_reload, st->last_crouch);
        buf_appendf(line, sizeof(line), &off, ",\"team_scores\":[%d,%d]",
                    st->team_score_a, st->team_score_b);
        {
            double out_ping = (st->ping_ms >= 0.0)
                                  ? st->ping_ms
                                  : ((st->server_ping_ms > 0) ? (double)st->server_ping_ms : -1.0);
            buf_appendf(line, sizeof(line), &off,
                        ",\"ping_ms\":%.1f,\"fps\":%.1f,\"manual\":%d", out_ping,
                        st->fps, st->manual_control ? 1 : 0);
            if (st->server_ping_ms > 0) {
                buf_appendf(line, sizeof(line), &off, ",\"server_ping_ms\":%lld",
                            (long long)st->server_ping_ms);
            }
            if (st->self_dead && st->killer_sid > 0) {
                buf_appendf(line, sizeof(line), &off, ",\"killer_sid\":%d", st->killer_sid);
                const Peer *kp = peer_by_sid(st, st->killer_sid);
                if (kp && kp->name[0]) {
                    char esc_kn[96];
                    json_escape_ascii(kp->name, esc_kn, sizeof(esc_kn));
                    buf_appendf(line, sizeof(line), &off, ",\"killer_name\":\"%s\"", esc_kn);
                }
            }
        }

        buf_appendf(line, sizeof(line), &off, ",\"raw_frames\":[");
        for (int i = 0; i < st->raw_count && off < sizeof(line) - 64; i++) {
            const RawFrame *rf = &st->raw[i];
            buf_appendf(line, sizeof(line), &off,
                        "%s{\"type\":\"%s\",\"argc\":%d,\"args\":[", i ? "," : "",
                        rf->type, rf->argc);
            for (int a = 0; a < rf->argc && a < RAW_ARG_MAX && off < sizeof(line) - 64; a++) {
                if (a) buf_appendf(line, sizeof(line), &off, ",");
                switch (rf->arg_kind[a]) {
                    case MPV_STR:
                        buf_appendf(line, sizeof(line), &off, "\"%s\"", rf->arg_str[a]);
                        break;
                    case MPV_BOOL:
                        buf_appendf(line, sizeof(line), &off, "%d", rf->arg_num[a] != 0.0 ? 1 : 0);
                        break;
                    case MPV_NIL:
                        buf_appendf(line, sizeof(line), &off, "null");
                        break;
                    default:
                        buf_appendf(line, sizeof(line), &off, "%.6g", rf->arg_num[a]);
                        break;
                }
            }
            buf_appendf(line, sizeof(line), &off, "]}");
        }
        buf_appendf(line, sizeof(line), &off, "]");

        buf_appendf(line, sizeof(line), &off, ",\"peers\":[");
        for (int i = 0; i < st->snap_count && off < sizeof(line) - 160; i++) {
            const PeerSnapshot *sn = &st->snap[i];
            buf_appendf(
                line, sizeof(line), &off,
                "%s{\"sid\":%d,\"player_id\":%d,\"name\":\"%s\",\"class_index\":%d,\"team\":%d,"
                "\"score\":%d,\"kills\":%d,\"deaths\":%d,\"streak\":%d,"
                "\"pos\":[%.3f,%.3f,%.3f],\"vel\":[%.3f,%.3f,%.3f],"
                "\"yaw\":%.5f,\"pitch\":%.5f,\"hp\":%.1f,\"max_hp\":%.1f,"
                "\"weapon\":%d,\"on_ground\":%d,\"crouch\":%.3f,\"tick\":%lld}",
                i ? "," : "", sn->sid, sn->player_id, sn->name, sn->class_index, sn->team,
                sn->score, sn->kills, sn->deaths, sn->streak, sn->x, sn->y, sn->z, sn->vx, sn->vy,
                sn->vz, sn->yaw, sn->pitch, sn->hp, sn->max_hp, sn->weapon, sn->on_ground,
                sn->crouch, sn->tick);
        }
        buf_appendf(line, sizeof(line), &off, "]");

        buf_appendf(line, sizeof(line), &off, ",\"leaderboard\":[");
        for (int i = 0; i < st->snap_count && off < sizeof(line) - 128; i++) {
            const PeerSnapshot *sn = &st->snap[i];
            buf_appendf(
                line, sizeof(line), &off,
                "%s{\"sid\":%d,\"name\":\"%s\",\"score\":%d,\"kills\":%d,\"deaths\":%d,\"team\":%d}",
                i ? "," : "", sn->sid, sn->name, sn->score, sn->kills, sn->deaths, sn->team);
        }
        buf_appendf(line, sizeof(line), &off, "]");

        buf_appendf(line, sizeof(line), &off, ",\"chat\":[");
        {
            int start = (st->chat_ring_head - st->chat_ring_count + 8) % 8;
            for (int i = 0; i < st->chat_ring_count && off < sizeof(line) - 180; i++) {
                int idx = (start + i) % 8;
                buf_appendf(line, sizeof(line), &off, "%s\"%s\"", i ? "," : "",
                            st->chat_ring[idx]);
            }
        }
        buf_appendf(line, sizeof(line), &off, "]");

        buf_appendf(line, sizeof(line), &off, ",\"events\":[");
        for (int i = 0; i < st->event_count && off < sizeof(line) - 256; i++) {
            const CaptureEvent *ev = &st->events[i];
            if (strcmp(ev->kind, "kill") == 0) {
                buf_appendf(
                    line, sizeof(line), &off,
                    "%s{\"tick\":%lld,\"kind\":\"kill\",\"sid\":%d,"
                    "\"killer_sid\":%d,\"killer_name\":\"%s\","
                    "\"victim_sid\":%d,\"victim_name\":\"%s\","
                    "\"weapon_id\":%d,\"amount\":%.3f,\"extra\":\"%s\"}",
                    i ? "," : "", ev->tick, ev->sid, ev->killer_sid, ev->killer_name,
                    ev->victim_sid, ev->victim_name, ev->weapon_id, ev->amount, ev->extra);
            } else {
                buf_appendf(line, sizeof(line), &off,
                            "%s{\"tick\":%lld,\"kind\":\"%s\",\"sid\":%d,"
                            "\"amount\":%.3f,\"extra\":\"%s\"}",
                            i ? "," : "", ev->tick, ev->kind, ev->sid, ev->amount, ev->extra);
            }
        }
        buf_appendf(line, sizeof(line), &off, "]");

        if (st->pred_valid) {
            buf_appendf(line, sizeof(line), &off,
                        ",\"prediction\":{\"px\":%.3f,\"py\":%.3f,"
                        "\"pz\":%.3f,\"err\":%.4f}",
                        st->pred_x, st->pred_y, st->pred_z,
                        sqrt((st->pred_x - px) * (st->pred_x - px) +
                             (st->pred_y - py) * (st->pred_y - py) +
                             (st->pred_z - pz) * (st->pred_z - pz)));
        } else {
            buf_appendf(line, sizeof(line), &off, ",\"prediction\":null");
        }

        buf_appendf(line, sizeof(line), &off,
                    ",\"shooting\":%d,\"ads\":%d,\"reloading\":%d}\n",
                    st->last_sent_shoot, st->last_sent_ads, st->last_sent_reload);

        if (off < sizeof(line) && off >= 2 && line[off - 1] == '\n') {
            shard_write_line(st, line, off, 0);
            if (st->first_t_ms == 0 || t_ms < st->first_t_ms) st->first_t_ms = t_ms;
            if (t_ms > st->last_t_ms) st->last_t_ms = t_ms;
            st->tick++;
            st->raw_count = 0;
            st->event_count = 0;
            st->snap_count = 0;
        }
    }
}

static void handle_s2c(KrState *st, Transport *t, const uint8_t *payload, size_t len) {
    st->s2c_total++;
    if (len < 2) return;
    /* S2C frames carry a 2-byte trailing pad stripped before MessagePack decode. */
    MpRd rd;
    rd.data = payload;
    rd.len = len - 2;
    rd.pos = 0;
    MpTree *tree = &st->s2c_tree;
    tree->node_count = 0;
    tree->link_count = 0;
    tree->err = 0;
    size_t root = mp_tree_read(tree, &rd, 0);
    if (tree->err) {
        st->decode_errors++;
        return;
    }
    const MpNode *rn = &tree->nodes[root];
    if (rn->kind != MPV_ARRAY || rn->count < 1) {
        st->decode_errors++;
        return;
    }
    const MpNode *wire_node = node_child(tree, rn, 0);
    if (!wire_node || wire_node->kind != MPV_STR) {
        st->decode_errors++;
        return;
    }
    /* The wire name is NOT NUL terminated in the frame buffer. Every dispatch
     * comparison must therefore be length bounded (mp_str_eq), never strcmp. */
    char wire[32];
    mp_str_copy(wire_node, wire, sizeof(wire));
    /* Capture the frame verbatim BEFORE dispatch, so even a frame we do not
     * understand ends up in the shard. */
    capture_raw_frame(st, wire, tree, rn, rn->count - 1);
    if (st->trace) {
        log_msg("TRACE s2c wire='%s' argc=%zu", wire, rn->count);
        /* Dump the first few arguments so the frame shape can be checked
         * against the shipped client without a debugger. */
        for (size_t ti = 1; ti < rn->count && ti <= 6; ti++) {
            const MpNode *a = node_child(tree, rn, ti);
            if (!a) continue;
            if (a->kind == MPV_ARRAY) {
                char abuf[256];
                size_t o = 0;
                for (size_t k = 0; k < a->count && k < 12; k++) {
                    const MpNode *v = node_child(tree, a, k);
                    if (!v) break;
                    o += (size_t)snprintf(abuf + o, sizeof(abuf) - o, "%s%lld", o ? "," : "",
                                          (long long)mp_num(v, -999999));
                }
                log_msg("TRACE   arg%zu = [len=%zu %s]", ti, a->count, abuf);
            } else {
                log_msg("TRACE   arg%zu = %lld", ti, (long long)mp_num(a, -999999));
            }
        }
    }
    /* Frame counter keyed by wire name hash. */
    uint8_t ck = 0;
    for (size_t i = 0; i < wire_node->v.s.len; i++)
        ck = (uint8_t)(ck * 31u + wire_node->v.s.p[i]);
    st->frame_counts[ck]++;
    if (st->trace) {
        log_msg("TRACE frame wire=\"%s\" top_count=%zu", wire, rn->count);
        if (mp_str_eq(wire_node, "init") != 0) {
            log_msg("TRACE init raw hex:");
            for (size_t i = 0; i < len && i < 256; i++) {
                if (i % 16 == 0) fprintf(stderr, "    ");
                fprintf(stderr, "%02x ", payload[i]);
                if (i % 16 == 15) fprintf(stderr, "\n");
            }
            fprintf(stderr, "\n");
        }
    }

    /* args[k] is child k+1 of the root array (child 0 is the wire name). */
    const MpNode *args = NULL;
    size_t nargs = 0;
    if (rn->count > 1) {
        args = node_child(tree, rn, 1);
        nargs = rn->count - 1;
    }
    (void)args;
    (void)nargs;

#define ARG(i) node_child(tree, rn, (i) + 1)

    int64_t t_ms = now_wall_ms();

    if (mp_str_eq(wire_node, "io-init") != 0) {
        char sid[80];
        if (mp_str_copy(ARG(0), sid, sizeof(sid)) > 0) {
            snprintf(st->self_socket_id, sizeof(st->self_socket_id), "%s", sid);
            log_msg("io-init socket_id=%s", sid);
        }
    } else if (mp_str_eq(wire_node, "load") != 0) {
        log_msg("server sent load signal, replying C2S load");
        c2s_send_simple(st, t, "load");
    } else if (mp_str_eq(wire_node, "init") != 0) {
        /* init[0]=map_index init[17]=sessionId init[18]=roundId */
        if (st->trace) {
            log_msg("TRACE init: argc=%zu", rn->count);
            for (size_t i = 0; i + 1 < rn->count; i++) {
                const MpNode *a = node_child(tree, rn, i + 1);
                const char *kind = "?";
                switch (a->kind) {
                    case MPV_NIL: kind = "nil"; break;
                    case MPV_BOOL: kind = "bool"; break;
                    case MPV_INT: kind = "int"; break;
                    case MPV_UINT: kind = "uint"; break;
                    case MPV_F64: kind = "f64"; break;
                    case MPV_STR: kind = "str"; break;
                    case MPV_BIN: kind = "bin"; break;
                    case MPV_ARRAY: kind = "arr"; break;
                    case MPV_MAP: kind = "map"; break;
                }
                char svbuf[64];
                if (a->kind == MPV_STR) {
                    mp_str_copy(a, svbuf, sizeof(svbuf));
                } else {
                    svbuf[0] = '\0';
                }
                log_msg("TRACE   init[%zu] kind=%s count=%zu val=%s", i, kind, a->count,
                        (a->kind == MPV_ARRAY || a->kind == MPV_MAP) ? "-" : svbuf);
            }
        }
        int map_idx = (int)mp_num(ARG(0), -1);
        int host_custom = 0;
        const MpNode *host_n = ARG(5);
        if (host_n) {
            if (host_n->kind == MPV_BOOL && host_n->v.b) host_custom = 1;
            else if (host_n->kind == MPV_STR && host_n->v.s.len > 0) host_custom = 1;
            else if ((host_n->kind == MPV_INT && host_n->v.i != 0) ||
                     (host_n->kind == MPV_UINT && host_n->v.u != 0))
                host_custom = 1;
        }
        /* init[14] is isOfficialCustom (oc=1 for featured custom modes like Parkour/Raid;
         * normal public matches send false). init[9] is customsData (nil for official maps). */
        int is_official_custom = 0;
        const MpNode *off_n = ARG(14);
        if (off_n && off_n->kind != MPV_NIL) {
            is_official_custom = mp_bool(off_n, 0);
        }
        int has_custom_data = 0;
        const MpNode *cd_n = ARG(9);
        if (cd_n && cd_n->kind != MPV_NIL) {
            has_custom_data = 1;
        }
        int cfg_custom = 0;
        char wire_map_name[64];
        wire_map_name[0] = '\0';
        const MpNode *cfg_map = ARG(6);
        if (cfg_map && cfg_map->kind == MPV_MAP) {
            for (size_t k = 0; k + 1 < cfg_map->count; k += 2) {
                const MpNode *kn = node_child(tree, cfg_map, k);
                const MpNode *vn = node_child(tree, cfg_map, k + 1);
                if ((mp_str_eq(kn, "name") || mp_str_eq(kn, "map") || mp_str_eq(kn, "mapName")) &&
                    vn && vn->kind == MPV_STR) {
                    mp_str_copy(vn, wire_map_name, sizeof(wire_map_name));
                } else if (mp_str_eq(kn, "cs") || mp_str_eq(kn, "custom") ||
                           mp_str_eq(kn, "isCustom")) {
                    if (mp_bool(vn, 0) || mp_num(vn, 0.0) != 0.0) cfg_custom = 1;
                }
            }
        }
        /* init arg[17] = sessionId, arg[18] = roundId (1-based over the frame). */
        mp_str_copy(ARG(17), st->room_id, sizeof(st->room_id));
        mp_str_copy(ARG(18), st->round_id, sizeof(st->round_id));

        if (map_idx < 0 || map_idx >= 47 || host_custom || is_official_custom || has_custom_data || cfg_custom) {
            log_msg("rejecting custom lobby gameId=%s map=%d (host=%d oc=%d cdata=%d cfg_custom=%d)",
                    st->room_id[0] ? st->room_id : "unknown", map_idx, host_custom,
                    is_official_custom, has_custom_data, cfg_custom);
            st->reject_custom = 1;
            return;
        }
        set_state_map(st, map_idx, wire_map_name);
        st->init_seen = 1;
        st->init_seen_mono = now_monotonic();
        log_msg("init map_index=%d map_name=%s room=%s round=%s", st->map_index, st->map_name,
                st->room_id, st->round_id);
        /* The shipped client does NOT send "en" here. It sends ["load"],
         * waits for a truthy ["ready", 1], sends the ["sb", "welc", name]
         * welcome packet and only then sends the 35 element enter array.
         * See crates/kr-app/src/live_join.rs:426 and :463. */
    } else if (mp_str_eq(wire_node, "ready") != 0) {
        /* ["ready", 1] is truthy and means the lobby accepted the load. The
         * shipped client then sends the welcome packet, which is where the
         * player name travels. ["ready", 0] or a bare ["ready"] is falsy and
         * the shipped client closes the socket instead. */
        int is_ready = mp_bool(ARG(0), 0);
        log_msg("server ready is_ready=%d", is_ready);
        if (is_ready && !st->reject_custom) {
            /* The welcome packet carries the player name and must precede the
             * enter array, exactly as the shipped client does it. */
            /* ABTEST: welcome packet disabled */
            c2s_send_enter(st, t, st->class_index, st->player_name);
            st->enter_sent_mono = now_monotonic();
            st->enter_attempts++;
        }
    } else if (mp_str_eq(wire_node, "start") != 0) {
        log_msg("match start");
        st->entered_game = 1;
        if (st->round_ended || st->self_dead) {
            st->round_ended = 0;
            st->respawn_at = now_monotonic() + 0.5;
        }
    } else if (mp_str_eq(wire_node, "end") != 0) {
        log_msg("match end, scheduling re-enter for next round");
        st->round_ended = 1;
        st->self_dead = 1;
        st->respawn_at = now_monotonic() + 5.0;
    } else if (mp_str_eq(wire_node, "pi") != 0) {
        if (!st->no_heartbeat) {
            st->po_sent_mono = now_monotonic();
            c2s_send_simple(st, t, "po");
        }
    } else if (mp_str_eq(wire_node, "0") != 0 || mp_str_eq(wire_node, "a") != 0) {
        /* ADD_PLAYERS ("0") and mid-match ADD_PLAYER ("a"):
         * Flat array of 53-field slots (or single slot in "a"). */
        const MpNode *flat = ARG(0);
        size_t start_off = 0;
        size_t total_len = 0;
        if (flat && flat->kind == MPV_ARRAY && flat->count >= 6) {
            total_len = flat->count;
        } else if (mp_str_eq(wire_node, "a") != 0 && rn->count >= 7 &&
                   ARG(0) && ARG(0)->kind == MPV_STR &&
                   ARG(1) && (ARG(1)->kind == MPV_INT || ARG(1)->kind == MPV_UINT)) {
            /* Top-level flat ["a", sock, sid, x, y, z, name, ...] */
            flat = rn;
            start_off = 1;
            total_len = rn->count;
        }
        if (flat && total_len > start_off) {
            capture_event(st, "roster", -1, (double)(total_len - start_off), NULL);
            size_t step = ADD_PLAYERS_STRIDE;
            for (size_t off = start_off; off + 6 <= total_len; off += step) {
                size_t avail = total_len - off;
                const MpNode *f0 = node_child(tree, flat, off + 0);
                const MpNode *f1 = node_child(tree, flat, off + 1);
                char sock[80];
                mp_str_copy(f0, sock, sizeof(sock));
                int32_t sid = (int32_t)mp_num(f1, -1);
                if (sid < 0) {
                    if (avail < ADD_PLAYERS_STRIDE) break;
                    continue;
                }
                Peer *p = peer_by_sid(st, sid);
                if (!p) {
                    if (avail < ADD_PLAYERS_STRIDE) break;
                    continue;
                }
                if (sock[0]) snprintf(p->socket_id, sizeof(p->socket_id), "%s", sock);
                p->x = mp_num(node_child(tree, flat, off + 2), p->x);
                p->y = mp_num(node_child(tree, flat, off + 3), p->y);
                p->z = mp_num(node_child(tree, flat, off + 4), p->z);
                char nm[48], al[48];
                nm[0] = '\0';
                al[0] = '\0';
                mp_str_copy(node_child(tree, flat, off + 5), nm, sizeof(nm));
                if (avail > 28) {
                    mp_str_copy(node_child(tree, flat, off + 28), al, sizeof(al));
                }
                const char *real_name = al[0] ? al : nm;
                if (real_name[0]) {
                    snprintf(p->name, sizeof(p->name), "%s", real_name);
                } else if (!p->name[0]) {
                    if (st->self_socket_id[0] && sock[0] &&
                        strcmp(sock, st->self_socket_id) == 0 && st->player_name[0]) {
                        snprintf(p->name, sizeof(p->name), "%s", st->player_name);
                    } else {
                        snprintf(p->name, sizeof(p->name), "Guest_%d", sid);
                    }
                }
                if (avail > 6) p->class_index = (int)mp_num(node_child(tree, flat, off + 6), p->class_index);
                if (avail > 7) p->hp = (int)mp_num(node_child(tree, flat, off + 7), 100);
                if (avail > 8) p->max_hp = (int)mp_num(node_child(tree, flat, off + 8), 100);
                if (avail > 9) p->team = (int)mp_num(node_child(tree, flat, off + 9), p->team);
                if (avail > 18) p->yaw = mp_num(node_child(tree, flat, off + 18), p->yaw);
                if (avail > 44) p->is_bot_wire = mp_bool(node_child(tree, flat, off + 44), 0);
                p->seen = 1;
                if (st->self_socket_id[0] && sock[0] && strcmp(sock, st->self_socket_id) == 0) {
                    st->self_sid = sid;
                    st->self_sid_known = 1;
                    st->self_peer_idx = (int)(p - st->peers);
                    st->entered_game = 1;
                    if (p->hp > 0) {
                        st->self_dead = 0;
                        st->round_ended = 0;
                    }
                    log_msg("self player sid=%d name=%s hp=%d", sid, p->name, p->hp);
                    kn_policy_set_self_sid(sid);
                }
                policy_feed_peer(st, p);
                if (avail < ADD_PLAYERS_STRIDE) break;
            }
            st->last_add_t_ms = t_ms;
        }
    } else if (mp_str_eq(wire_node, "00") != 0) {
        /* UPDATE_NAMES ("00"): [[socket_id, name, alias, ...], keepOpen]. */
        const MpNode *list = ARG(0);
        if (list && list->kind == MPV_ARRAY) {
            for (size_t i = 0; i + 1 < list->count; i += 3) {
                char sock[80], nm[48], al[48];
                sock[0] = nm[0] = al[0] = '\0';
                mp_str_copy(node_child(tree, list, i), sock, sizeof(sock));
                mp_str_copy(node_child(tree, list, i + 1), nm, sizeof(nm));
                if (i + 2 < list->count) {
                    mp_str_copy(node_child(tree, list, i + 2), al, sizeof(al));
                }
                const char *real_name = al[0] ? al : nm;
                if (!sock[0] || !real_name[0]) continue;
                for (int k = 0; k < st->peer_count; k++) {
                    if (strcmp(st->peers[k].socket_id, sock) == 0) {
                        snprintf(st->peers[k].name, sizeof(st->peers[k].name), "%s", real_name);
                    }
                }
            }
        }
    } else if (mp_str_eq(wire_node, "k") != 0) {
        /* UPDATE_PLAYERS: flat array of 13-field slots. */
        const MpNode *flat = ARG(0);
        if (flat && flat->kind == MPV_ARRAY) {
            /* Weapon slot autodetect.
             *
             * The in-house server puts the weapon id at slot 9 and the public
             * lobby at slot 12 of the same 13-slot block. Rather than
             * guessing, score both candidates over the first frame: a weapon
             * id is a small non-negative integer, and the public layout puts
             * it in the LAST slot of the block. The candidate that looks like
             * a weapon across every player wins and is then locked for the
             * rest of the session. */
            if (!st->weapon_index_locked) {
                /* Primary discriminator: slot 11.
                 *   in-house (kr-server replication.rs encode_update_players):
                 *   [0]=sid [1]=x [2]=y [3]=z [4]=yaw [5]=pitch [6]=stepVal
                 *   [7]=onGround [8]=crouchVal [9]=weapon [10]=aimVal
                 *   [11]=grapple (NIL) [12]=ping
                 *   public lobby:
                 *   [0]=sid [1]=x [2]=y [3]=z [4]=yaw [5]=pitch [6]=stepVal
                 *   [7]=onGround [8..11]=ints [12]=weapon
                 * so slot 11 is NIL for our own server and a plain integer on
                 * the public lobby. That is a binary discriminator, no
                 * heuristic needed.
                 *
                 * Fallback when slot 11 is inconclusive: score the two
                 * candidate weapon slots, since a weapon id is a small
                 * non-negative integer. */
                int nil11 = 0, num11 = 0, score9 = 0, score12 = 0, nplayers = 0;
                for (size_t off = 0; off + UPDATE_PLAYERS_STRIDE <= flat->count;
                     off += UPDATE_PLAYERS_STRIDE) {
                    const MpNode *s11 = node_child(tree, flat, off + 11);
                    const MpNode *w9 = node_child(tree, flat, off + 9);
                    const MpNode *w12 = node_child(tree, flat, off + 12);
                    if (!s11 || !w9 || !w12) continue;
                    if (s11->kind == MPV_NIL) nil11++;
                    else if (s11->kind == MPV_INT || s11->kind == MPV_UINT ||
                             s11->kind == MPV_F64) num11++;
                    if (w9->kind == MPV_INT || w9->kind == MPV_UINT) {
                        int64_t v9 = mp_num(w9, -1);
                        if (v9 >= 0 && v9 < 256) score9++;
                    }
                    if (w12->kind == MPV_INT || w12->kind == MPV_UINT) {
                        int64_t v12 = mp_num(w12, -1);
                        if (v12 >= 0 && v12 < 256) score12++;
                    }
                    nplayers++;
                }
                if (nplayers > 0) {
                    if (nil11 > num11) {
                        st->weapon_index = 9;
                        log_msg("weapon slot autodetect: in-house layout (off+9), "
                                "slot11 nil=%d num=%d",
                                nil11, num11);
                    } else if (num11 > nil11) {
                        st->weapon_index = 12;
                        log_msg("weapon slot autodetect: public layout (off+12), "
                                "slot11 nil=%d num=%d",
                                nil11, num11);
                    } else if (score12 > score9) {
                        st->weapon_index = 12;
                        log_msg("weapon slot autodetect: public layout (off+12) by score %d vs %d",
                                score12, score9);
                    } else {
                        st->weapon_index = 9;
                        log_msg("weapon slot autodetect: in-house layout (off+9) by score %d vs %d",
                                score9, score12);
                    }
                    st->weapon_index_locked = 1;
                }
            }

            for (size_t off = 0; off + UPDATE_PLAYERS_STRIDE <= flat->count;
                 off += UPDATE_PLAYERS_STRIDE) {
                /* UPDATE_PLAYERS is also FLAT: 13 slots per player. */
                int32_t sid = (int32_t)mp_num(node_child(tree, flat, off + 0), -1);
                /* Prefer fresh S2C "l" (SYNC_PLAYER) for self when <= 120ms old,
                 * but accept 10-20 Hz S2C "k" (UPDATE_PLAYERS) whenever "l" is
                 * stale so self->pos tracks authoritative server position continuously. */
                int is_self = (st->self_sid >= 0 && sid == st->self_sid);
                if (is_self && st->last_sync_t_ms > 0 && (t_ms - st->last_sync_t_ms) <= 120) {
                    continue;
                }
                Peer *p = peer_by_sid(st, sid);
                if (!p) continue;
                double prev_x = p->x, prev_z = p->z;
                int64_t prev_t = st->last_self_pos_t_ms;
                p->x = mp_num(node_child(tree, flat, off + 1), p->x);
                p->y = mp_num(node_child(tree, flat, off + 2), p->y);
                p->z = mp_num(node_child(tree, flat, off + 3), p->z);
                double yaw_deg = mp_num(node_child(tree, flat, off + 4), 0);
                double pitch_deg = mp_num(node_child(tree, flat, off + 5), 0);
                p->yaw = yaw_deg * 3.14159265358979323846 / 180.0;
                p->pitch = pitch_deg * 3.14159265358979323846 / 180.0;
                p->on_ground = mp_bool(node_child(tree, flat, off + 7), 0);
                p->crouch = mp_num(node_child(tree, flat, off + 8), p->crouch);
                /* Weapon index differs between shapes:
                 *   in-house: sid,x,y,z,yaw,pitch,?,onGround,?,weapon  (off+9)
                 *   public  : sid,x,y,z,yaw,pitch,step,onGround,?,?,?,?,weapon (off+12)
                 * Autodetect once per session by checking which slot holds a
                 * plausible weapon id (weapons are small positive ints and the
                 * public slot is the LAST field of the 13-slot block). */
                p->weapon = (int)mp_num(node_child(tree, flat, off + st->weapon_index),
                                        p->weapon);
                if (is_self) {
                    if (p->on_ground) p->vy = 0.0;
                    if (prev_t > 0 && t_ms > prev_t && (t_ms - prev_t) < 500 &&
                        (st->last_sync_t_ms <= 0 || (t_ms - st->last_sync_t_ms) > 120)) {
                        double dt_s = (double)(t_ms - prev_t) / 1000.0;
                        double evx = (p->x - prev_x) / dt_s;
                        double evz = (p->z - prev_z) / dt_s;
                        if (fabs(evx) < 120.0 && fabs(evz) < 120.0) {
                            p->vx = evx;
                            p->vz = evz;
                        }
                    }
                    st->last_self_pos_t_ms = t_ms;
                }
                p->seen = 1;
                policy_feed_peer(st, p);
            }
        }
    } else if (mp_str_eq(wire_node, "l") != 0) {
        /* SYNC_PLAYER: authoritative local state, 26+ fields.
         * Krunker expects C2S PONG "v" in reply to every S2C "l". */
        c2s_send_simple(st, t, "v");
        const MpNode *arr = ARG(0);
        if (arr && arr->kind == MPV_ARRAY && arr->count >= SYNC_PLAYER_MIN_FIELDS &&
            st->self_sid >= 0) {
            /* Consume ack_seq ring slot without inflating ping_ms with ~1Hz "l" batching delay.
             * Prefer Krunker's authoritative sync_ping field (arr[1]) when positive. */
            uint32_t ack_seq = (uint32_t)mp_num(node_child(tree, arr, 0), 0.0);
            if (ack_seq > 0) {
                uint32_t slot = ack_seq & (RTT_RING_SZ - 1);
                if (st->input_sent_seq[slot] == ack_seq) {
                    st->input_sent_seq[slot] = 0;
                }
            }
            double sync_ping = mp_num(node_child(tree, arr, 1), -1.0);
            if (sync_ping > 0.0) {
                st->server_ping_ms = (int64_t)llround(sync_ping);
                record_rtt_sample(st, sync_ping);
            }
            Peer *p = self_peer(st);
            if (!p) p = peer_by_sid(st, st->self_sid);
            if (p) {
                /* SYNC_PLAYER is a FLAT array of 26 scalars:
                 * 0=inputSN 1=ping 2=x 3=y 4=z 5=velY 6=velX 7=velZ 8=yaw
                 * 9=onGround 17=weapon */
                double old_x = p->x, old_z = p->z;
                double prev_vis_x = p->x + st->pred_corr_x;
                double prev_vis_y = p->y + st->pred_corr_y;
                double prev_vis_z = p->z + st->pred_corr_z;
                p->x = mp_num(node_child(tree, arr, 2), p->x);
                p->y = mp_num(node_child(tree, arr, 3), p->y);
                p->z = mp_num(node_child(tree, arr, 4), p->z);
                /* replication.rs encodes vel in units/ms; the shard stores units/s. */
                p->vy = mp_num(node_child(tree, arr, 5), 0.0) * 1000.0;
                p->vx = mp_num(node_child(tree, arr, 6), 0.0) * 1000.0;
                p->vz = mp_num(node_child(tree, arr, 7), 0.0) * 1000.0;
                if (st->manual_control != 1) {
                    double syaw = mp_num(node_child(tree, arr, 8), p->yaw);
                    while (syaw > 3.14159265358979323846) syaw -= 6.28318530717958647692;
                    while (syaw < -3.14159265358979323846) syaw += 6.28318530717958647692;
                    p->yaw = syaw;
                }
                p->on_ground = mp_bool(node_child(tree, arr, 9), 0);
                if (!st->self_dead && ack_seq > 0 && st->last_sent_seq > ack_seq) {
                    uint32_t start = ack_seq + 1;
                    uint32_t end = st->last_sent_seq;
                    if (end - start >= 30) start = end - 29;
                    for (uint32_t s = start; s <= end; s++) {
                        const InputHist *h = &st->input_hist[s & 63];
                        if (h->seq == s) {
                            double hdt = (h->dt_ms > 0.0) ? h->dt_ms : INPUT_DT_MS;
                            kn_policy_step_client_pred(&p->x, &p->y, &p->z,
                                                       &p->vx, &p->vy, &p->vz,
                                                       &p->on_ground,
                                                       h->yaw, h->move_dir,
                                                       h->jump, h->crouch,
                                                       hdt / 1000.0);
                        }
                    }
                }
                if (!st->self_dead && hypot(p->x - prev_vis_x, p->z - prev_vis_z) < 30.0 &&
                    fabs(p->y - prev_vis_y) < 18.0) {
                    st->pred_corr_x = prev_vis_x - p->x;
                    st->pred_corr_y = prev_vis_y - p->y;
                    st->pred_corr_z = prev_vis_z - p->z;
                } else {
                    st->pred_corr_x = 0.0;
                    st->pred_corr_y = 0.0;
                    st->pred_corr_z = 0.0;
                }
                p->crouch = mp_num(node_child(tree, arr, 16), p->crouch);
                p->weapon = (int)mp_num(node_child(tree, arr, 17), p->weapon);
                p->seen = 1;
                /* If we were waiting for respawn and the server teleported us
                 * to a new spawn point, mark ourselves alive again. */
                if (st->self_dead && (hypot(p->x - old_x, p->z - old_z) > 15.0 ||
                                      (p->hp > 0 && now_monotonic() >= st->respawn_at - 1.5))) {
                    st->self_dead = 0;
                    st->killer_sid = 0;
                    st->round_ended = 0;
                    if (p->hp <= 0) p->hp = p->max_hp > 0 ? p->max_hp : 100;
                    log_msg("self respawned via sync to (%.1f, %.1f, %.1f)",
                            p->x, p->y, p->z);
                }
                st->last_sync_t_ms = t_ms;
                st->last_self_pos_t_ms = t_ms;
                policy_feed_peer(st, p);
            }
        }
    } else if (mp_str_eq(wire_node, "h") != 0) {
        /* CHANGE_HEALTH: flat ["h", health, sid_or_nil, srcX, srcZ, ...]
         * or nested ["h", [health, sid_or_nil, ...]]. */
        const MpNode *a0 = ARG(0);
        const MpNode *hp_node = NULL;
        const MpNode *sid_node = NULL;
        if (a0 && a0->kind == MPV_ARRAY && a0->count >= 1) {
            hp_node = node_child(tree, a0, 0);
            if (a0->count >= 2) sid_node = node_child(tree, a0, 1);
        } else if (a0) {
            hp_node = a0;
            sid_node = ARG(1);
        }
        if (hp_node) {
            int hp = (int)mp_num(hp_node, -1);
            if (hp >= 0) {
                int32_t target_sid = -1;
                if (sid_node && (sid_node->kind == MPV_INT || sid_node->kind == MPV_UINT)) {
                    target_sid = (int32_t)mp_num(sid_node, -1);
                } else {
                    target_sid = st->self_sid;
                }
                if (target_sid >= 0) {
                    Peer *p = peer_by_sid(st, target_sid);
                    if (p) {
                        p->hp = hp;
                        if (target_sid == st->self_sid) {
                            if (hp <= 0 && !st->self_dead) {
                                st->self_dead = 1;
                                st->respawn_at = now_monotonic() + 1.8;
                                log_msg("self hp=0, scheduling respawn in 1.8s");
                            } else if (hp > 0 && st->self_dead) {
                                st->self_dead = 0;
                                st->killer_sid = 0;
                                st->round_ended = 0;
                                log_msg("self respawned via health update (hp=%.0f)", (double)hp);
                            }
                        }
                        policy_feed_peer(st, p);
                    }
                }
            }
        }
    } else if (mp_str_eq(wire_node, "t") != 0) {
        /* UPDATE_TIMER: [mm:ss, state, millisecondsLeft]. */
        const MpNode *arr = ARG(0);
        if (arr && arr->kind == MPV_ARRAY) {
            char mmss[32];
            snprintf(mmss, sizeof(mmss), "%s", "");
            mp_str_copy(node_child(tree, arr, 0), mmss, sizeof(mmss));
            st->timer_text[0] = '\0';
            snprintf(st->timer_text, sizeof(st->timer_text), "%s", mmss);
            st->timer_ms = (int64_t)mp_num(node_child(tree, arr, 2), 0);
            if (st->timer_ms > 0) {
                struct timespec ts = {st->timer_ms / 1000,
                                      (st->timer_ms % 1000) * 1000000L};
                clock_gettime(CLOCK_MONOTONIC, &st->deadline);
                st->deadline.tv_sec += ts.tv_sec;
                st->deadline.tv_nsec += ts.tv_nsec;
                if (st->deadline.tv_nsec >= 1000000000L) {
                    st->deadline.tv_sec++;
                    st->deadline.tv_nsec -= 1000000000L;
                }
            }
            log_msg("timer %s (%lld ms)", st->timer_text, (long long)st->timer_ms);
        }
    } else if (mp_str_eq(wire_node, "ai") != 0) {
        /* AI: the positions of the bots in the match.
         *
         * The payload is a flat array of 9-field slots:
         *   [sid, x, y, z, vx, vy, vz, ?, ?]
         * The reference client's "ai" frame shows exactly this shape, e.g.
         *   ["ai", [1, -26, 48, 29, 0, 0, 0, 0, 0, 2, -153, 48, 143, ...]]
         * so each bot occupies 9 consecutive elements. These are real bot
         * positions, which is exactly what the policy needs to aim at a
         * moving opponent. */
        const MpNode *flat = ARG(0);
        if (flat && flat->kind == MPV_ARRAY) {
            enum { AI_STRIDE = 9 };
            for (size_t off = 0; off + AI_STRIDE <= flat->count; off += AI_STRIDE) {
                const MpNode *f0 = node_child(tree, flat, off + 0);
                int32_t raw_id = (int32_t)mp_num(f0, -1);
                if (raw_id < 0 || raw_id >= 1000) continue;
                /* Offset AI entity IDs into 10000+ namespace so they NEVER clobber
                 * real player sids (especially self_sid=1) or pollute leaderboard. */
                Peer *p = peer_by_sid(st, 10000 + raw_id);
                if (!p) continue;
                p->is_bot_wire = 1;
                p->x = mp_num(node_child(tree, flat, off + 1), p->x);
                p->y = mp_num(node_child(tree, flat, off + 2), p->y);
                p->z = mp_num(node_child(tree, flat, off + 3), p->z);
                p->vx = mp_num(node_child(tree, flat, off + 4), p->vx);
                p->vy = mp_num(node_child(tree, flat, off + 5), p->vy);
                p->vz = mp_num(node_child(tree, flat, off + 6), p->vz);
                p->seen = 1;
                policy_feed_peer(st, p);
            }
            st->ai_frames++;
        }
    } else if (mp_str_eq(wire_node, "aai") != 0) {
        /* AAI: the AI / bot roster the lobby knows about. On the public lobby
         * this is how the server tells us which sids are bots, which the
         * policy uses to decide whether a peer is a real opponent. */
        const MpNode *arr = ARG(0);
        if (arr && arr->kind == MPV_ARRAY) {
            for (size_t i = 0; i < arr->count; i++) {
                const MpNode *n = node_child(tree, arr, i);
                if (!n) continue;
                if (n->kind == MPV_ARRAY) {
                    /* [sid, ...] per bot. */
                    int32_t sid = (int32_t)mp_num(node_child(tree, n, 0), -1);
                    Peer *p = peer_by_sid(st, sid);
                    if (p) p->is_bot_wire = 1;
                } else {
                    /* A bare sid. */
                    int32_t sid = (int32_t)mp_num(n, -1);
                    Peer *p = peer_by_sid(st, sid);
                    if (p) p->is_bot_wire = 1;
                }
            }
            st->aai_frames++;
        }
    } else if (mp_str_eq(wire_node, "ch") != 0 || mp_str_eq(wire_node, "chi") != 0) {
        /* ADD_CHAT ("ch") / ADD_CHAT_I18N ("chi"): keep recent chat messages. */
        const MpNode *arr = ARG(0);
        if (arr && arr->kind == MPV_ARRAY && arr->count >= 1) {
            char msg[256];
            char sender[64];
            msg[0] = '\0';
            sender[0] = '\0';
            mp_str_copy(node_child(tree, arr, 0), msg, sizeof(msg));
            if (arr->count >= 2) {
                mp_str_copy(node_child(tree, arr, 1), sender, sizeof(sender));
            }
            if (msg[0]) {
                char combined[256];
                if (sender[0] && strcmp(wire, "ch") == 0) {
                    snprintf(combined, sizeof(combined), "%s: %s", sender, msg);
                } else {
                    snprintf(combined, sizeof(combined), "%s", msg);
                }
                snprintf(st->last_chat, sizeof(st->last_chat), "%s", combined);
                push_chat_msg(st, combined);
                st->chat_frames++;
            }
        }
    } else if (mp_str_eq(wire_node, "sb") != 0) {
        /* SHOW_SPEECH_BUBBLE ("sb"): ["sb", html, ms?, sigh?]. The lobby sends
         * it for the welcome banner and for kill messages. It is a text
         * frame, so it is captured and counted, but it carries no player
         * state. */
        st->misc_frames++;
        capture_event(st, "speech_bubble", -1, 0.0, NULL);
    } else if (mp_str_eq(wire_node, "s") != 0) {
        /* PLAYER_SOUND ("s"): a sound event from a player. Not needed for the
         * bot, but counted so it does not show up as an unknown frame. */
        st->sound_frames++;
    } else if (mp_str_eq(wire_node, "9") != 0) {
        /* SHOW_TRACER ("9"): a bullet tracer between two points. It carries
         * the shooter and the hit point, so it is a real combat signal. */
        const MpNode *arr = ARG(0);
        if (arr && arr->kind == MPV_ARRAY && arr->count >= 2) {
            int32_t sid = (int32_t)mp_num(node_child(tree, arr, 0), -1);
            double tx = mp_num(node_child(tree, arr, 1), 0.0);
            double ty = mp_num(node_child(tree, arr, 2), 0.0);
            double tz = mp_num(node_child(tree, arr, 3), 0.0);
            Peer *p = peer_by_sid(st, sid);
            if (p) {
                p->tracer_x = tx;
                p->tracer_y = ty;
                p->tracer_z = tz;
                p->tracer_seen = 1;
                policy_feed_peer(st, p);
            }
            st->tracer_frames++;
        }
    } else if (mp_str_eq(wire_node, "uid") != 0) {
        /* UID: the account id assigned to this anonymous session. */
        const MpNode *arr = ARG(0);
        if (arr && arr->kind == MPV_ARRAY) {
            char uid[64];
            mp_str_copy(node_child(tree, arr, 0), uid, sizeof(uid));
            if (uid[0]) {
                snprintf(st->uid, sizeof(st->uid), "%s", uid);
                log_msg("uid = %s", uid);
            }
        }
    } else if (mp_str_eq(wire_node, "cntry") != 0) {
        /* CNTRY: the country the lobby thinks we are in. */
        const MpNode *arr = ARG(0);
        if (arr && arr->kind == MPV_ARRAY) {
            char c[16];
            mp_str_copy(node_child(tree, arr, 0), c, sizeof(c));
            log_msg("lobby country = %s", c);
        }
    } else if (mp_str_eq(wire_node, "ts") != 0) {
        /* TEAM_SCORE ("ts"): the team scoreboard. */
        const MpNode *arr = ARG(0);
        if (arr && arr->kind == MPV_ARRAY && arr->count >= 2) {
            st->team_score_a = (int)mp_num(node_child(tree, arr, 0), 0);
            st->team_score_b = (int)mp_num(node_child(tree, arr, 1), 0);
        }
    } else if (mp_str_eq(wire_node, "inst-id") != 0) {
        /* INST_ID: the server assigns our instance id. */
        const MpNode *arr = ARG(0);
        if (arr && arr->kind == MPV_ARRAY) {
            char id[64];
            mp_str_copy(node_child(tree, arr, 0), id, sizeof(id));
            if (id[0]) {
                snprintf(st->instance_id, sizeof(st->instance_id), "%s", id);
                log_msg("instance id = %s", id);
            }
        }
    } else if (mp_str_eq(wire_node, "abd") != 0) {
        /* ABD (match settings / map metadata). We only need the map index out
         * of it so the LOS module can load the right map file. */
        const MpNode *arr = ARG(0);
        if (arr && arr->kind == MPV_ARRAY) {
            for (size_t i = 0; i + 1 < arr->count; i++) {
                const MpNode *k = node_child(tree, arr, i);
                const MpNode *v = node_child(tree, arr, i + 1);
                char key[64];
                mp_str_copy(k, key, sizeof(key));
                if (strcmp(key, "mapIndex") == 0 || strcmp(key, "map") == 0) {
                    int mi = (int)mp_num(v, -1);
                    if (mi >= 0 && mi != st->map_index) {
                        set_state_map(st, mi, NULL);
                        log_msg("abd map index = %d (%s)", mi, st->map_name);
                    }
                }
            }
        }
    } else if (mp_str_eq(wire_node, "fe") != 0) {
        /* FE: the lobby rejected our enter. The public lobby sends this
         * instead of ADD_PLAYERS when the enter payload shape is wrong. */
        st->enter_rejected++;
        log_msg("ENTER REJECTED by lobby (fe), enter_rejected=%llu",
                (unsigned long long)st->enter_rejected);
    } else if (mp_str_eq(wire_node, "warsClan") != 0) {
        /* WARS_CLAN: clan info, not needed for the bot. */
        st->misc_frames++;
    } else if (mp_str_eq(wire_node, "pir") != 0) {
        /* SOCKET_PING_RESULT: the server's ping answer (scalar or 1-elem array). */
        const MpNode *a0 = ARG(0);
        if (a0) {
            double sp = -1.0;
            if (a0->kind == MPV_ARRAY && a0->count >= 1) {
                sp = mp_num(node_child(tree, a0, 0), -1.0);
            } else if (a0->kind == MPV_UINT || a0->kind == MPV_INT || a0->kind == MPV_F64) {
                sp = mp_num(a0, -1.0);
            }
            if (sp > 0.0) st->server_ping_ms = (int64_t)llround(sp);
        }
        if (st->po_sent_mono > 0.0) {
            double po_rtt = (now_monotonic() - st->po_sent_mono) * 1000.0;
            st->po_sent_mono = 0.0;
            record_rtt_sample(st, po_rtt);
        }
    } else if (mp_str_eq(wire_node, "frs") != 0) {
        /* ENTER_GAME ("frs"): the server confirms our entry into the match. */
        log_msg("ENTER_GAME confirmed");
        st->entered_game = 1;
        st->self_dead = 0;
        st->round_ended = 0;
        if (st->self_sid >= 0) {
            Peer *me = self_peer(st);
            if (!me) me = peer_by_sid(st, st->self_sid);
            if (me && me->hp <= 0) {
                me->hp = me->max_hp > 0 ? me->max_hp : 100;
                policy_feed_peer(st, me);
            }
        }
    } else if (mp_str_eq(wire_node, "f") != 0) {
        /* SYNC_FAILED [code]: the server rejected our input window. We must
         * drop the queued input and let the next "q" window resync, otherwise
         * our input sequence keeps drifting from the server's. */
        int code = (int)mp_num(ARG(0), 0);
        log_msg("SYNC_FAILED code=%d, dropping input window", code);
        st->sync_failed++;
        st->need_resync = 1;
        memset(st->input_hist, 0, sizeof(st->input_hist));
        st->pred_corr_x = 0.0;
        st->pred_corr_y = 0.0;
        st->pred_corr_z = 0.0;
    } else if (mp_str_eq(wire_node, "7") != 0) {
        /* UPDATE_LEADERS: [sid, score, ...] (or flat pairs/triples). Keeps the local scoreboard. */
        const MpNode *arr = ARG(0);
        if (arr && arr->kind == MPV_ARRAY) {
            int32_t sid = (int32_t)mp_num(node_child(tree, arr, 0), -1);
            int score = (int)mp_num(node_child(tree, arr, 1), 0);
            Peer *p = peer_by_sid(st, sid);
            if (p) {
                p->score = score;
                if (arr->count >= 3) p->kills = (int)mp_num(node_child(tree, arr, 2), p->kills);
                if (arr->count >= 4) p->deaths = (int)mp_num(node_child(tree, arr, 3), p->deaths);
                policy_feed_peer(st, p);
            }
            st->leader_updates++;
        }
    } else if (mp_str_eq(wire_node, "uamo") != 0) {
        /* UPDATE_AMMO: [sid, ammoInMag, reserveAmmo]. The policy needs the
         * reserve count to decide a reload. */
        const MpNode *arr = ARG(0);
        if (arr && arr->kind == MPV_ARRAY) {
            int32_t sid = (int32_t)mp_num(node_child(tree, arr, 0), -1);
            int mag = (int)mp_num(node_child(tree, arr, 1), 0);
            int reserve = (int)mp_num(node_child(tree, arr, 2), 0);
            Peer *p = peer_by_sid(st, sid);
            if (p) {
                p->ammo = mag;
                if (mag > p->max_ammo) p->max_ammo = mag;
                p->ammo_reserve = reserve;
                p->ammo_seen = 1;
                policy_feed_peer(st, p);
            }
        }
    } else if (mp_str_eq(wire_node, "3") != 0) {
        /* KILL_PLAYER ("3"): [victimSid, victimDeaths, killerSid, deathStats, killInfo, hideFeed] */
        st->kills_seen++;
        int32_t victim_sid = (int32_t)mp_num(ARG(0), -1);
        int victim_deaths = (int)mp_num(ARG(1), 0);
        int32_t raw_killer = (int32_t)mp_num(ARG(2), 0);
        int32_t killer_sid = (raw_killer > 0) ? raw_killer : -1;
        int weapon_id = -1;
        const MpNode *kill_info = ARG(4);
        if (kill_info) {
            if (kill_info->kind == MPV_INT || kill_info->kind == MPV_UINT ||
                kill_info->kind == MPV_F64) {
                weapon_id = (int)mp_num(kill_info, -1);
            } else if (kill_info->kind == MPV_MAP) {
                for (size_t mi = 0; mi < kill_info->count; mi++) {
                    size_t k_idx = tree->links[kill_info->link_at + mi * 2];
                    size_t v_idx = tree->links[kill_info->link_at + mi * 2 + 1];
                    const MpNode *kn = &tree->nodes[k_idx];
                    const MpNode *vn = &tree->nodes[v_idx];
                    if (mp_str_eq(kn, "wId") != 0 && vn->kind != MPV_NIL) {
                        weapon_id = (int)mp_num(vn, -1);
                        break;
                    }
                }
            }
        }
        Peer *kp = (killer_sid > 0) ? peer_by_sid(st, killer_sid) : NULL;
        Peer *vp = (victim_sid > 0) ? peer_by_sid(st, victim_sid) : NULL;
        if (weapon_id < 0 && kp) weapon_id = kp->weapon;
        if (kp && killer_sid != victim_sid) {
            kp->kills++;
            kp->streak++;
        }
        if (vp) {
            vp->deaths = (victim_deaths > 0) ? victim_deaths : (vp->deaths + 1);
            vp->streak = 0;
            vp->hp = 0;
            policy_feed_peer(st, vp);
        }
        kn_policy_squad_on_death(victim_sid, killer_sid);
        if (st->self_sid >= 0 && victim_sid == st->self_sid) {
            st->self_dead = 1;
            st->killer_sid = (killer_sid > 0 && killer_sid != st->self_sid) ? killer_sid : 0;
            st->respawn_at = now_monotonic() + 3.2;
            log_msg("self killed by sid=%d weapon=%d, scheduling respawn in 3.2s",
                    killer_sid, weapon_id);
        }
        char kname[48], vname[48];
        peer_display_name(st, kp, killer_sid, kname, sizeof(kname));
        peer_display_name(st, vp, victim_sid, vname, sizeof(vname));
        capture_kill_event(st, killer_sid, kname, victim_sid, vname, weapon_id);
    } else if (mp_str_eq(wire_node, "4") != 0) {
        st->damage_seen++;
        capture_event(st, "damage", (int)mp_num(ARG(0), -1), mp_num(ARG(1), 0.0), NULL);
    } else if (mp_str_eq(wire_node, "2") != 0) {
        int32_t sid = (int32_t)mp_num(ARG(0), -1);
        for (int i = 0; i < st->peer_count; i++) {
            if (st->peers[i].sid == sid) {
                if (i == st->self_peer_idx) {
                    st->self_peer_idx = -1;
                } else if (i < st->self_peer_idx) {
                    st->self_peer_idx--;
                }
                memmove(&st->peers[i], &st->peers[i + 1],
                        (size_t)(st->peer_count - i - 1) * sizeof(Peer));
                st->peer_count--;
                memset(&st->peers[st->peer_count], 0, sizeof(Peer));
                st->peers[st->peer_count].sid = -1;
                break;
            }
        }
    } else if (mp_str_eq(wire_node, "error") != 0 || mp_str_eq(wire_node, "dc") != 0) {
        char m[160];
        mp_str_copy(ARG(0), m, sizeof(m));
        log_msg("server %s: %s", wire, m[0] ? m : "?");
        /* Record the server error so the shard says WHY the session ended
         * and so the pool can tell a server cut from a clean run. */
        st->server_error_seen = 1;
        st->server_error_count++;
        snprintf(st->server_error, sizeof(st->server_error), "%s", m);
        capture_event(st, "server_error", -1, 0.0, m);
    } else {
        /* Unknown frame type. Log it once per type so the shard records what
         * the server actually sent and a missing handler is visible instead
         * of silently dropping data. */
        if (!st->unknown_seen[wire[0] & 0xff]) {
            st->unknown_seen[wire[0] & 0xff] = 1;
            log_msg("unhandled S2C frame type '%c' (arg_count=%zu, raw=%s)", wire[0] ? wire[0] : '?',
                    ARG(0) ? ARG(0)->count : (size_t)0, wire);
        }
        st->unknown_frames++;
    }
#undef ARG
}

/* ------------------------------------------------------------------ */
/* HTTP helper for seek-game                                           */
/* ------------------------------------------------------------------ */

typedef struct {
    int status;
    char body[4096];
} HttpResp;

/* Extra request headers, "Key: Value\r\n" each, already CRLF terminated. */
typedef struct {
    char buf[8192];
    size_t len;
} HttpExtraHeaders;

static void http_extra_add(HttpExtraHeaders *h, const char *line) {
    size_t n = strlen(line);
    if (h->len + n + 1 >= sizeof(h->buf)) return;
    memcpy(h->buf + h->len, line, n);
    h->len += n;
    h->buf[h->len] = '\0';
}

static void base64_encode(const uint8_t *data, size_t len, char *out, size_t cap);

static int http_get_ex(const char *url, const char *proxy_url, const HttpExtraHeaders *extra,
                       HttpResp *out) {
    char host[256], path[8192], proxy_host[256], proxy_user[384], proxy_pass[384];
    /* port stays 0 until the URL is parsed, so the scheme default
     * (80 for http, 443 for https) applies when the URL has no explicit port. */
    int port = 0;
    proxy_host[0] = proxy_user[0] = proxy_pass[0] = '\0';
    int proxy_port = 0;

    const char *rest = url;
    int use_tls = 0;
    if (strncmp(rest, "http://", 7) == 0) {
        rest += 7;
    } else if (strncmp(rest, "https://", 8) == 0) {
        rest += 8;
        use_tls = 1;
    }
    const char *slash = strchr(rest, '/');
    const char *hostend = slash ? slash : rest + strlen(rest);
    {
        const char *at = strrchr(rest, '@');
        const char *hp = at ? at + 1 : rest;
        const char *he = (at && at < hostend) ? at : hostend;
        const char *colon = NULL;
        for (const char *p = hp; p < he; p++) {
            if (*p == ':') colon = p;
        }
        size_t n = colon ? (size_t)(colon - hp) : (size_t)(he - hp);
        if (n >= sizeof(host)) n = sizeof(host) - 1;
        memcpy(host, hp, n);
        host[n] = '\0';
        if (colon) port = atoi(colon + 1);
        if (!slash) snprintf(path, sizeof(path), "/");
        else snprintf(path, sizeof(path), "%s", slash);
    }
    if (port <= 0) port = use_tls ? 443 : 80;

    if (proxy_url && *proxy_url) {
        const char *pr = proxy_url;
        if (strncmp(pr, "socks5://", 9) == 0) {
            pr += 9;
        } else if (strncmp(pr, "socks5h://", 10) == 0) {
            pr += 10;
        } else if (strncmp(pr, "http://", 7) == 0) {
            pr += 7;
        }
        const char *at = strrchr(pr, '@');
        const char *hp = at ? at + 1 : pr;
        if (at) {
            char cred[384];
            size_t n = (size_t)(at - pr);
            if (n >= sizeof(cred)) n = sizeof(cred) - 1;
            memcpy(cred, pr, n);
            cred[n] = '\0';
            char *colon = strchr(cred, ':');
            if (colon) {
                *colon = '\0';
                snprintf(proxy_user, sizeof(proxy_user), "%s", cred);
                snprintf(proxy_pass, sizeof(proxy_pass), "%s", colon + 1);
            }
        }
        const char *colon = strrchr(hp, ':');
        if (colon) {
            size_t n = (size_t)(colon - hp);
            if (n >= sizeof(proxy_host)) n = sizeof(proxy_host) - 1;
            memcpy(proxy_host, hp, n);
            proxy_host[n] = '\0';
            proxy_port = atoi(colon + 1);
        } else {
            snprintf(proxy_host, sizeof(proxy_host), "%s", hp);
            proxy_port = 80;
        }
    }

    Transport t;
    memset(&t, 0, sizeof(t));
    if (proxy_host[0]) {
        if (use_tls) {
            /* https through an HTTP proxy: CONNECT the tunnel first, then run
             * TLS over it, then issue the plain GET inside the tunnel. */
            char peer[320];
            t.fd = http_connect(proxy_url, host, port, peer, sizeof(peer));
            if (t.fd < 0) return -1;
            log_msg("http_get: tunnel established to %s:%d via %s:%d", host, port, proxy_host,
                    proxy_port);
            if (start_tls(&t, host) != 0) {
                ssl_close(&t);
                close(t.fd);
                return -1;
            }
        } else {
            t.fd = tcp_connect(proxy_host, proxy_port, 10);
            if (t.fd < 0) return -1;
        }
        char req[10240];
        int n = snprintf(req, sizeof(req),
                         "GET %s HTTP/1.1\r\nHost: %s\r\nUser-Agent: kn_krunker/1\r\n"
                         "Accept: application/json\r\n",
                         path, host);
        if (proxy_user[0] || proxy_pass[0]) {
            char raw[400], enc[600];
            int rl = snprintf(raw, sizeof(raw), "%s:%s", proxy_user, proxy_pass);
            base64_encode((const uint8_t *)raw, rl > 0 ? (size_t)rl : 0, enc, sizeof(enc));
            n = snprintf(req, sizeof(req),
                         "GET %s HTTP/1.1\r\nHost: %s\r\nUser-Agent: kn_krunker/1\r\n"
                         "Accept: application/json\r\nProxy-Authorization: Basic %s\r\n",
                         path, host, enc);
        }
        if (n <= 0 || (size_t)n >= sizeof(req)) {
            ssl_close(&t);
            close(t.fd);
            return -1;
        }
        if (extra && extra->len) {
            int en = snprintf(req + n, sizeof(req) - (size_t)n, "%s", extra->buf);
            if (en < 0 || (size_t)en >= sizeof(req) - (size_t)n) {
                ssl_close(&t);
                close(t.fd);
                return -1;
            }
            n += en;
        }
        int cn = snprintf(req + n, sizeof(req) - (size_t)n, "Connection: close\r\n\r\n");
        if (cn < 0 || (size_t)cn >= sizeof(req) - (size_t)n) {
            ssl_close(&t);
            close(t.fd);
            return -1;
        }
        n += cn;
        if (transport_write(&t, (const uint8_t *)req, (size_t)n) != 0) {
            ssl_close(&t);
            close(t.fd);
            return -1;
        }
    } else {
        t.fd = tcp_connect(host, port, 10);
        if (t.fd < 0) return -1;
        if (use_tls) {
            if (start_tls(&t, host) != 0) {
                ssl_close(&t);
                close(t.fd);
                return -1;
            }
        }
        char req[10240];
        int n = snprintf(req, sizeof(req),
                         "GET %s HTTP/1.1\r\nHost: %s\r\nUser-Agent: kn_krunker/1\r\n"
                         "Accept: application/json\r\n",
                         path, host);
        if (n <= 0 || (size_t)n >= sizeof(req)) {
            ssl_close(&t);
            close(t.fd);
            return -1;
        }
        if (extra && extra->len) {
            int en = snprintf(req + n, sizeof(req) - (size_t)n, "%s", extra->buf);
            if (en < 0 || (size_t)en >= sizeof(req) - (size_t)n) {
                ssl_close(&t);
                close(t.fd);
                return -1;
            }
            n += en;
        }
        int cn = snprintf(req + n, sizeof(req) - (size_t)n, "Connection: close\r\n\r\n");
        if (cn < 0 || (size_t)cn >= sizeof(req) - (size_t)n) {
            ssl_close(&t);
            close(t.fd);
            return -1;
        }
        n += cn;
        if (transport_write(&t, (const uint8_t *)req, (size_t)n) != 0) {
            ssl_close(&t);
            close(t.fd);
            return -1;
        }
    }

    size_t blen = 0;
    char buf[4096];
    int r;
    while ((r = transport_read(&t, (uint8_t *)buf, sizeof(buf), 15000)) > 0) {
        size_t take = (size_t)r;
        if (blen + take >= sizeof(out->body)) take = sizeof(out->body) - blen - 1;
        memcpy(out->body + blen, buf, take);
        blen += take;
        out->body[blen] = '\0';
        if (blen + 1 >= sizeof(out->body)) break;
    }
    ssl_close(&t);
    close(t.fd);
    char *hdr_end = strstr(out->body, "\r\n\r\n");
    if (!hdr_end) {
        log_msg("http_get: no header terminator, body=%.200s", out->body);
        return -1;
    }
    out->status = atoi(out->body + 9);
    log_msg("http_get: status=%d body_len=%zu", out->status, strlen(out->body));
    char *body = hdr_end + 4;
    size_t bl = strlen(body);
    memmove(out->body, body, bl + 1);
    return 0;
}

/* Minimal HTTP POST with a JSON body, used for the crucible anonymous login.
 * Returns 0 on a completed exchange; out->status holds the HTTP status.
 * The crucible login does NOT go through the proxy: it is a direct https
 * call to crucible.frvr.com. */
static int http_post_json(const char *url, const char *proxy_url, const char *body,
                           const char *origin, HttpResp *out) {
    char host[256], path[1024];
    int port = 0;
    const char *rest = url;
    int use_tls = 0;
    if (strncmp(rest, "http://", 7) == 0) {
        rest += 7;
    } else if (strncmp(rest, "https://", 8) == 0) {
        rest += 8;
        use_tls = 1;
    }
    const char *slash = strchr(rest, '/');
    const char *hostend = slash ? slash : rest + strlen(rest);
    {
        const char *colon = NULL;
        for (const char *q = rest; q < hostend; q++) {
            if (*q == ':') colon = q;
        }
        size_t n = colon ? (size_t)(colon - rest) : (size_t)(hostend - rest);
        if (n >= sizeof(host)) n = sizeof(host) - 1;
        memcpy(host, rest, n);
        host[n] = '\0';
        if (colon) port = atoi(colon + 1);
        if (!slash) snprintf(path, sizeof(path), "/");
        else snprintf(path, sizeof(path), "%s", slash);
    }
    if (port <= 0) port = use_tls ? 443 : 80;

    Transport t;
    memset(&t, 0, sizeof(t));
    if (proxy_url && *proxy_url) {
        char proxy_host[256];
        int proxy_port = 0;
        const char *pr = proxy_url;
        if (strncmp(pr, "socks5://", 9) == 0) {
            pr += 9;
        } else if (strncmp(pr, "socks5h://", 10) == 0) {
            pr += 10;
        } else if (strncmp(pr, "http://", 7) == 0) {
            pr += 7;
        }
        const char *at = strrchr(pr, '@');
        const char *hp = at ? at + 1 : pr;
        const char *colon = strrchr(hp, ':');
        if (colon) {
            size_t n = (size_t)(colon - hp);
            if (n >= sizeof(proxy_host)) n = sizeof(proxy_host) - 1;
            memcpy(proxy_host, hp, n);
            proxy_host[n] = '\0';
            proxy_port = atoi(colon + 1);
        } else {
            snprintf(proxy_host, sizeof(proxy_host), "%s", hp);
            proxy_port = 80;
        }
        if (use_tls) {
            char peer[320];
            t.fd = http_connect(proxy_url, host, port, peer, sizeof(peer));
            if (t.fd < 0) return -1;
            if (start_tls(&t, host) != 0) {
                close(t.fd);
                return -1;
            }
        } else {
            t.fd = tcp_connect(proxy_host, proxy_port, 10);
            if (t.fd < 0) return -1;
        }
    } else {
        t.fd = tcp_connect(host, port, 10);
        if (t.fd < 0) return -1;
        if (use_tls) {
            if (start_tls(&t, host) != 0) {
                close(t.fd);
                return -1;
            }
        }
    }
    char req[2048];
    int n = snprintf(req, sizeof(req),
                     "POST %s HTTP/1.1\r\nHost: %s\r\nUser-Agent: %s\r\n"
                     "Content-Type: application/json\r\nAccept: */*\r\n"
                     "Accept-Language: en-US,en;q=0.6\r\n",
                     path, host, KN_BROWSER_UA);
    if (origin && *origin) {
        n += snprintf(req + n, sizeof(req) - (size_t)n, "Origin: %s\r\n", origin);
        n += snprintf(req + n, sizeof(req) - (size_t)n, "Referer: %s/\r\n", origin);
    }
    n += snprintf(req + n, sizeof(req) - (size_t)n, "Content-Length: %zu\r\n", strlen(body));
    n += snprintf(req + n, sizeof(req) - (size_t)n, "Connection: close\r\n\r\n");
    n += snprintf(req + n, sizeof(req) - (size_t)n, "%s", body);
    if (n <= 0 || (size_t)n >= sizeof(req) ||
        transport_write(&t, (const uint8_t *)req, (size_t)n) != 0) {
        ssl_close(&t);
        close(t.fd);
        return -1;
    }
    memset(out, 0, sizeof(*out));
    size_t blen = 0;
    char buf[4096];
    int r;
    while ((r = transport_read(&t, (uint8_t *)buf, sizeof(buf), 15000)) > 0) {
        size_t take = (size_t)r;
        if (blen + take >= sizeof(out->body)) take = sizeof(out->body) - blen - 1;
        memcpy(out->body + blen, buf, take);
        blen += take;
        out->body[blen] = '\0';
        if (blen + 1 >= sizeof(out->body)) break;
    }
    ssl_close(&t);
    close(t.fd);
    char *hdr_end = strstr(out->body, "\r\n\r\n");
    if (!hdr_end) return -1;
    out->status = atoi(out->body + 9);
    char *b = hdr_end + 4;
    size_t bl = strlen(b);
    memmove(out->body, b, bl + 1);
    return 0;
}

/* Percent-encode a string for use in a URL query value. */
static void url_encode(const char *in, char *out, size_t cap) {
    static const char *hex = "0123456789ABCDEF";
    size_t n = 0;
    for (const unsigned char *q = (const unsigned char *)in; *q; q++) {
        if (isalnum(*q) || *q == '-' || *q == '_' || *q == '.' || *q == '~') {
            if (n + 1 >= cap) break;
            out[n++] = (char)*q;
        } else {
            if (n + 3 >= cap) break;
            out[n++] = '%';
            out[n++] = hex[(*q >> 4) & 0xf];
            out[n++] = hex[*q & 0xf];
        }
    }
    out[n] = '\0';
}

/* Extract a JSON string field value: "key":"value" -> value copied to out. */
static int json_str(const char *json, const char *key, char *out, size_t cap) {
    char pat[128];
    snprintf(pat, sizeof(pat), "\"%s\"", key);
    const char *p = strstr(json, pat);
    if (!p) return -1;
    p += strlen(pat);
    while (*p == ' ' || *p == ':') p++;
    if (*p != '"') return -1;
    p++;
    size_t n = 0;
    while (*p && *p != '"' && n + 1 < cap) {
        if (*p == '\\' && p[1]) {
            p++;
            switch (*p) {
                case 'n':
                    out[n++] = '\n';
                    break;
                case 't':
                    out[n++] = '\t';
                    break;
                default:
                    out[n++] = *p;
                    break;
            }
            p++;
            continue;
        }
        out[n++] = *p++;
    }
    out[n] = '\0';
    return 0;
}

/* Extract a JSON integer field value: "key":123 -> *out = 123. */
static int json_int(const char *json, const char *key, int *out) {
    char pat[128];
    snprintf(pat, sizeof(pat), "\"%s\"", key);
    const char *p = strstr(json, pat);
    if (!p) return -1;
    p += strlen(pat);
    while (*p == ' ' || *p == '\t' || *p == ':') p++;
    if (!(*p == '-' || isdigit((unsigned char)*p))) return -1;
    char *endp = NULL;
    long v = strtol(p, &endp, 10);
    if (endp == p) return -1;
    *out = (int)v;
    return 0;
}

#define KR_FALLBACK_VERSION_ID "0QqL4WfzFekBNWPZM9Pkjy5yhF6y0ZOP"
#define KR_CLIENT_UA                                                                               \
    "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) "                      \
    "Chrome/131.0.0.0 Safari/537.36"

typedef struct {
    int loaded;
    int used_fallback;
    char version_id[128];
    char client_build[64];
    char client_version[32];
    char client_key[128];
    char bundle_url[256];
} KrClientMeta;

static KrClientMeta g_client_meta;

typedef struct {
    char game_id[128];
    char host[256];
    int port;
    int ws_port;
    char path[256];
    char client_key[128];
    char access_token[2048];
} KrLobbyMeta;

/* Dynamic-buffer HTTP GET used for client HTML/JS bundles and matchmaker
 * game-list payloads that exceed the 4 KB fixed HttpResp buffer. */
static int http_get_dyn(const char *url, const char *proxy_url, const char *cookie,
                        char **out_body, size_t *out_len, int *out_status, size_t max_bytes) {
    if (!url || !out_body || !out_status) return -1;
    *out_body = NULL;
    *out_status = 0;
    if (out_len) *out_len = 0;

    char host[256], path[1024];
    int port = 0;
    int use_tls = 0;
    const char *rest = url;
    if (strncmp(rest, "http://", 7) == 0) {
        rest += 7;
    } else if (strncmp(rest, "https://", 8) == 0) {
        rest += 8;
        use_tls = 1;
    } else {
        return -1;
    }
    const char *slash = strchr(rest, '/');
    const char *hostend = slash ? slash : rest + strlen(rest);
    const char *colon = NULL;
    for (const char *p = rest; p < hostend; p++) {
        if (*p == ':') colon = p;
    }
    size_t hn = colon ? (size_t)(colon - rest) : (size_t)(hostend - rest);
    if (hn >= sizeof(host)) hn = sizeof(host) - 1;
    memcpy(host, rest, hn);
    host[hn] = '\0';
    if (colon) port = atoi(colon + 1);
    if (!slash)
        snprintf(path, sizeof(path), "/");
    else
        snprintf(path, sizeof(path), "%s", slash);
    if (port <= 0) port = use_tls ? 443 : 80;

    Transport t;
    memset(&t, 0, sizeof(t));
    if (proxy_url && *proxy_url) {
        char peer[320];
        t.fd = http_connect(proxy_url, host, port, peer, sizeof(peer));
    } else {
        t.fd = tcp_connect(host, port, 10);
    }
    if (t.fd < 0) return -1;
    if (use_tls && start_tls(&t, host) != 0) {
        ssl_close(&t);
        close(t.fd);
        return -1;
    }

    char req[8192];
    char cookie_hdr[4200];
    cookie_hdr[0] = '\0';
    if (cookie && *cookie) {
        snprintf(cookie_hdr, sizeof(cookie_hdr), "Cookie: %s\r\n", cookie);
    }
    int n = snprintf(req, sizeof(req),
                     "GET %s HTTP/1.1\r\n"
                     "Host: %s\r\n"
                     "User-Agent: %s\r\n"
                     "Accept: */*\r\n"
                     "Accept-Encoding: identity\r\n"
                     "%s"
                     "Connection: close\r\n\r\n",
                     path, host, KR_CLIENT_UA, cookie_hdr);
    if (n <= 0 || (size_t)n >= sizeof(req) ||
        transport_write(&t, (const uint8_t *)req, (size_t)n) != 0) {
        ssl_close(&t);
        close(t.fd);
        return -1;
    }

    size_t cap = 16384;
    if (cap > max_bytes + 1) cap = max_bytes + 1;
    char *raw = (char *)malloc(cap);
    if (!raw) {
        ssl_close(&t);
        close(t.fd);
        return -1;
    }
    size_t len = 0;
    uint8_t chunk[8192];
    int r;
    while ((r = transport_read(&t, chunk, sizeof(chunk), 10000)) > 0) {
        if (len + (size_t)r + 1 > cap) {
            size_t ncap = cap * 2;
            if (ncap > max_bytes + 1) ncap = max_bytes + 1;
            if (ncap <= len + 1) break;
            char *nb = (char *)realloc(raw, ncap);
            if (!nb) break;
            raw = nb;
            cap = ncap;
        }
        size_t take = (size_t)r;
        if (len + take + 1 > cap) take = cap - len - 1;
        memcpy(raw + len, chunk, take);
        len += take;
        if (len + 1 >= max_bytes + 1) break;
    }
    raw[len] = '\0';
    ssl_close(&t);
    close(t.fd);

    char *hdr_end = strstr(raw, "\r\n\r\n");
    if (!hdr_end) {
        free(raw);
        return -1;
    }
    *out_status = atoi(raw + 9);
    char *body = hdr_end + 4;
    size_t blen = len - (size_t)(body - raw);
    memmove(raw, body, blen + 1);
    *out_body = raw;
    if (out_len) *out_len = blen;
    return 0;
}

/* Extract build tag, version string, and main JS bundle URL from krunker.io HTML. */
static void kr_extract_html_meta(const char *html, char *out_build, size_t build_cap,
                                 char *out_ver, size_t ver_cap, char *out_bundle,
                                 size_t bundle_cap) {
    if (out_build && build_cap) out_build[0] = '\0';
    if (out_ver && ver_cap) out_ver[0] = '\0';
    if (out_bundle && bundle_cap) out_bundle[0] = '\0';
    if (!html) return;

    if (out_build && build_cap) {
        const char *b = strstr(html, "build=");
        if (b) {
            b += 6;
            size_t n = 0;
            while (b[n] && (isalnum((unsigned char)b[n]) || b[n] == '_' || b[n] == '-') &&
                   n + 1 < build_cap) {
                out_build[n] = b[n];
                n++;
            }
            out_build[n] = '\0';
        }
    }
    if (out_ver && ver_cap) {
        const char *v = strstr(html, "version=\"");
        if (v) {
            v += 9;
            size_t n = 0;
            while (v[n] && v[n] != '"' && n + 1 < ver_cap) {
                if (!isalnum((unsigned char)v[n]) && v[n] != '.' && v[n] != '-') {
                    n = 0;
                    break;
                }
                out_ver[n] = v[n];
                n++;
            }
            out_ver[n] = '\0';
        }
    }
    if (out_bundle && bundle_cap) {
        const char *s = strstr(html, "src=\"./static/index-");
        if (!s) s = strstr(html, "src=\"/static/index-");
        if (s) {
            s += 5;
            const char *end = strchr(s, '"');
            if (end) {
                size_t slen = (size_t)(end - s);
                if (strncmp(s, "./", 2) == 0) {
                    s += 1;
                    slen -= 1;
                }
                if (slen > 0 && slen < bundle_cap - 24) {
                    snprintf(out_bundle, bundle_cap, "https://krunker.io%.*s", (int)slen, s);
                }
            }
        }
    }
}

/* Extract the live matchmaker version id ("v":"<32-char>") from /game-list JSON. */
static int kr_extract_version_from_gamelist(const char *json, char *out_v, size_t cap) {
    if (!json || !out_v || cap < 8) return -1;
    out_v[0] = '\0';
    const char *p = json;
    while ((p = strstr(p, "\"v\":\"")) != NULL) {
        p += 5;
        const char *e = strchr(p, '"');
        if (!e) break;
        size_t n = (size_t)(e - p);
        if (n >= 16 && n < cap) {
            int ok = 1;
            for (size_t i = 0; i < n; i++) {
                if (!isalnum((unsigned char)p[i]) && p[i] != '_' && p[i] != '-') {
                    ok = 0;
                    break;
                }
            }
            if (ok) {
                memcpy(out_v, p, n);
                out_v[n] = '\0';
                return 0;
            }
        }
        p = e + 1;
    }
    return -1;
}

/* Parse lobby metadata from a seek-game HTTP 200 JSON response. */
static int kr_parse_seek_lobby_meta(const char *body, KrLobbyMeta *meta) {
    if (!body || !meta) return -1;
    memset(meta, 0, sizeof(*meta));
    snprintf(meta->path, sizeof(meta->path), "/ws");
    if (json_str(body, "gameId", meta->game_id, sizeof(meta->game_id)) != 0) return -1;
    (void)json_str(body, "host", meta->host, sizeof(meta->host));
    (void)json_int(body, "port", &meta->port);
    (void)json_int(body, "wsPort", &meta->ws_port);
    char pbuf[256];
    if (json_str(body, "wsPath", pbuf, sizeof(pbuf)) == 0 && pbuf[0]) {
        snprintf(meta->path, sizeof(meta->path), "%s%.254s", pbuf[0] == '/' ? "" : "/", pbuf);
    } else if (json_str(body, "path", pbuf, sizeof(pbuf)) == 0 && pbuf[0]) {
        snprintf(meta->path, sizeof(meta->path), "%s%.254s", pbuf[0] == '/' ? "" : "/", pbuf);
    }
    if (json_str(body, "clientKey", meta->client_key, sizeof(meta->client_key)) != 0 ||
        !meta->client_key[0]) {
        (void)json_str(body, "clientId", meta->client_key, sizeof(meta->client_key));
    }
    if (json_str(body, "accessToken", meta->access_token, sizeof(meta->access_token)) != 0 ||
        !meta->access_token[0]) {
        (void)json_str(body, "at", meta->access_token, sizeof(meta->access_token));
    }
    return 0;
}

/* Build the wss:// URL and path/query from seek-game lobby metadata.
 * The matchmaker's "port" field (3000) is the game port, while the lobby
 * WebSocket listens on 443 unless wsPort or port_override is specified. */
static void kr_build_ws_url_from_lobby(const KrLobbyMeta *meta, const char *fallback_access_token,
                                       int port_override, char *out_ws_url, size_t ws_url_cap,
                                       char *out_host, size_t host_cap, int *out_port,
                                       char *out_path, size_t path_cap) {
    int port = 443;
    if (port_override > 0)
        port = port_override;
    else if (meta->ws_port > 0)
        port = meta->ws_port;
    const char *ck = meta->client_key[0] ? meta->client_key
                                         : (g_client_meta.client_key[0] ? g_client_meta.client_key
                                                                        : "");
    const char *at = meta->access_token[0] ? meta->access_token
                                           : (fallback_access_token ? fallback_access_token : "");
    const char *base_path = meta->path[0] ? meta->path : "/ws";
    char gq[256], cq[256], aq[4096];
    url_encode(meta->game_id, gq, sizeof(gq));
    url_encode(ck, cq, sizeof(cq));
    url_encode(at, aq, sizeof(aq));

    snprintf(out_host, host_cap, "%s", meta->host);
    *out_port = port;
    if (strchr(base_path, '?') != NULL) {
        snprintf(out_path, path_cap, "%s&gameId=%s&clientKey=%s&at=%s&luau=2", base_path, gq, cq,
                 aq);
    } else {
        snprintf(out_path, path_cap, "%s?gameId=%s&clientKey=%s&at=%s&luau=2", base_path, gq, cq,
                 aq);
    }
    snprintf(out_ws_url, ws_url_cap, "wss://%s:%d%s", meta->host, port, out_path);
}

/* Redact a matchmaker body before it goes into a log line: the lobby
 * accessToken and the clientKey are credentials. The lengths stay, so the
 * log still shows the shape of the answer. */
static void kr_redact_body(const char *body, char *out, size_t cap) {
    static const char *const secrets[] = {"accessToken", "clientKey", "validationToken",
                                          "captchaToken"};
    if (!out || cap == 0) return;
    if (!body || !*body) {
        if (cap) out[0] = '\0';
        return;
    }
    size_t n = 0;
    const char *p = body;
    while (*p && n + 1 < cap) {
        const char *hit = NULL;
        size_t hit_len = 0;
        for (size_t i = 0; i < sizeof(secrets) / sizeof(secrets[0]); i++) {
            char pat[64];
            snprintf(pat, sizeof(pat), "\"%s\":\"", secrets[i]);
            const char *h = strstr(p, pat);
            if (h && (!hit || h < hit)) {
                hit = h;
                hit_len = strlen(pat);
            }
        }
        if (!hit) {
            size_t take = strlen(p);
            if (take > cap - 1 - n) take = cap - 1 - n;
            memcpy(out + n, p, take);
            n += take;
            break;
        }
        size_t take = (size_t)(hit - p);
        if (take > cap - 1 - n) take = cap - 1 - n;
        memcpy(out + n, p, take);
        n += take;
        const char *vstart = hit + hit_len;
        const char *vend = strchr(vstart, '"');
        size_t vlen = vend ? (size_t)(vend - vstart) : 0;
        char red[64];
        int rn = snprintf(red, sizeof(red), "<redacted:%zuB>", vlen);
        if (rn > 0 && n + (size_t)rn < cap) {
            memcpy(out + n, red, (size_t)rn);
            n += (size_t)rn;
        }
        p = vend ? vend : vstart + vlen;
    }
    out[n] = '\0';
}

/* ------------------------------------------------------------------ */
/* Session                                                             */
/* ------------------------------------------------------------------ */

/* Which values the operator gave on the command line. A session file
 * reload must not overwrite those, but it must overwrite the tokens the
 * file carries, because those rotate and go stale. */
#define KR_CLI_SET_ACCESS_TOKEN (1u << 0)
#define KR_CLI_SET_VALIDATION_TOKEN (1u << 1)
#define KR_CLI_SET_DATA_QUERY (1u << 2)
#define KR_CLI_SET_REGION (1u << 3)
#define KR_CLI_SET_CAPTCHA_TOKEN (1u << 4)

typedef struct {
    const char *ws_url;
    const char *http_base;
    const char *proxy_url;
    const char *out_dir;
    const char *game_id;
    /* Set when the matchmaker answered CaptchaRequired for the current
     * egress IP. The pool then treats that egress as failed and re-picks a
     * different one instead of retrying the same gated IP. */
    int captcha_gated;
    int captcha_gate_count;
    int token_refresh_rate_limited;
    int64_t next_retry_after_ms;
    char last_seek_error_body[1024];
    const char *name;
    const char *summary_out;
    const char *title;
    int profile_id;
    int class_index;
    double duration_s;
    int use_proxy;
    int trace;
    /* Public krunker.io matchmaker options. */
    char region[64];
    char access_token[2048];
    char validation_token[4096];
    char captcha_token[4096];
    char captcha_bridge[512];
    char data_query[128];
    char client_version_id[128];
    char client_build[64];
    int client_meta_fallback;
    int matchmaker_port_override;
    int generate_token;
    int anonymous_login;
    int public_mode;
    char crucible_base[256];
    char client_id[80];
    /* --test-ws: dial a lobby directly with a fixed path, skipping the
     * matchmaker, so the websocket handshake can be isolated. */
    int test_ws;
    char test_ws_path[4096];
    /* WARP egress pool: pick one healthy member uniformly at random, sticky
     * for the life of this bot process. */
    char warp_pool_path[512];
    int warp_pool_enabled;
    char selected_proxy[256];
    char selected_egress[64];
    /* Writable copy of the proxy url: the warp pool overrides it at runtime. */
    char proxy_url_buf[256];
    /* Sticky lobby and named-lobby join options. */
    int sticky_mode;
    char target_game_id[128];
    int sticky_max_sessions;
    double sticky_session_cap_s;
    /* Sticky tracking across sessions (updated by run_session and main). */
    int session_index;
    long long room_occupancy_ms;
    int sticky_fallback;
    char sticky_fallback_reason[128];
    /* Last session telemetry returned to sticky loop. */
    long long last_span_ms;
    char last_game_id[128];
    char last_room_id[64];
    char last_end_reason[64];
    char last_server_error[64];
    int last_self_sid;
    int last_peer_count;
    uint64_t last_shard_records;
    /* Session file (--session-file PATH, default kn_session.env when readable). */
    char session_file[512];
    int session_file_explicit;
    int session_loaded;
    char session_cookie[4096];
    char matchmaker_cookie[4096];
    char session_client_key[128];
    char egress_hint[64];
    /* Explicit CLI egress override (--egress-mode warp|direct). Takes
     * precedence over session file EGRESS_HINT. */
    char egress_mode[16];
    /* Command line precedence, see the KR_CLI_SET_* masks above. */
    unsigned cli_set_mask;
    /* --dry-run: prove the matchmaker requests work with the session
     * values, without opening the game WebSocket and joining no lobby. */
    int dry_run;
    /* Diagnostic ablation flags for hypothesis testing. */
    int no_input;
    int no_heartbeat;
} KrConfig;

/* Write the per-match header sidecar next to the shard.
 *
 * The header is a SIDECAR, not a row, because every tick row carries a
 * per-record HMAC-SHA256 row_sig over the whole line with the row_sig
 * field zeroed. A header row would need a different signing rule, and the
 * sidecar needs no signing rule at all because it is not a row.
 *
 * The schema NAME lives here as the string "c11_krunker_v3". The rows keep
 * "schema_version": 2 as an INT, because python/compile_dataset.py rejects
 * any row whose schema_version is not the integer 2. */
static void fprint_json_str(FILE *fp, const char *src) {
    char esc[2048];
    json_escape_ascii(src ? src : "", esc, sizeof(esc));
    fputc('"', fp);
    fputs(esc, fp);
    fputc('"', fp);
}

static void write_match_header(const KrConfig *cfg, KrState *st, const char *shard_path,
                               const char *game_id) {
    char header_path[1300];
    if (!shard_path || !shard_path[0]) {
        if (cfg->summary_out && *cfg->summary_out) {
            snprintf(header_path, sizeof(header_path), "%s.header.json", cfg->summary_out);
        } else if (cfg->out_dir && *cfg->out_dir) {
            snprintf(header_path, sizeof(header_path), "%s/summary_krunker.header.json",
                     cfg->out_dir);
        } else {
            snprintf(header_path, sizeof(header_path), "summary_krunker.header.json");
        }
    } else {
        const char *dot = strrchr(shard_path, '.');
        if (dot && (size_t)(dot - shard_path) < sizeof(header_path) - 32) {
            size_t base = (size_t)(dot - shard_path);
            memcpy(header_path, shard_path, base);
            snprintf(header_path + base, sizeof(header_path) - base, ".header.json");
        } else {
            snprintf(header_path, sizeof(header_path), "%s.header.json", shard_path);
        }
    }

    FILE *fp = fopen(header_path, "wb");
    if (!fp) {
        log_msg("cannot open header sidecar %s", header_path);
        return;
    }
    fprintf(fp, "{\n");
    fprintf(fp, "  \"schema\": \"c11_krunker_v3\",\n");
    fprintf(fp, "  \"schema_version\": %d,\n", SHARD_SCHEMA_VERSION);
    fprintf(fp, "  \"title\": "); fprint_json_str(fp, cfg->title); fprintf(fp, ",\n");
    fprintf(fp, "  \"profile_id\": %d,\n", cfg->profile_id);
    fprintf(fp, "  \"match_id\": "); fprint_json_str(fp, st->match_id); fprintf(fp, ",\n");
    fprintf(fp, "  \"game_id\": "); fprint_json_str(fp, game_id); fprintf(fp, ",\n");
    fprintf(fp, "  \"target_game_id\": ");
    fprint_json_str(fp, cfg->target_game_id[0] ? cfg->target_game_id : (game_id ? game_id : ""));
    fprintf(fp, ",\n");
    fprintf(fp, "  \"round_id\": "); fprint_json_str(fp, st->round_id); fprintf(fp, ",\n");
    fprintf(fp, "  \"room_id\": "); fprint_json_str(fp, st->room_id); fprintf(fp, ",\n");
    fprintf(fp, "  \"room\": "); fprint_json_str(fp, st->room_id); fprintf(fp, ",\n");
    fprintf(fp, "  \"session_index\": %d,\n", cfg->session_index > 0 ? cfg->session_index : 1);
    fprintf(fp, "  \"room_occupancy_ms\": %lld,\n",
            (long long)(cfg->room_occupancy_ms + st->span_ms));
    fprintf(fp, "  \"sticky_fallback\": %s,\n", cfg->sticky_fallback ? "true" : "false");
    fprintf(fp, "  \"sticky_fallback_reason\": ");
    fprint_json_str(fp, cfg->sticky_fallback_reason);
    fprintf(fp, ",\n");
    fprintf(fp, "  \"end_reason\": "); fprint_json_str(fp, st->end_reason); fprintf(fp, ",\n");
    fprintf(fp, "  \"map_index\": %d,\n", st->map_index);
    fprintf(fp, "  \"map_name\": "); fprint_json_str(fp, st->map_name); fprintf(fp, ",\n");
    fprintf(fp, "  \"region\": "); fprint_json_str(fp, cfg->region); fprintf(fp, ",\n");
    fprintf(fp, "  \"shard_path\": "); fprint_json_str(fp, shard_path); fprintf(fp, ",\n");
    fprintf(fp, "  \"session_nonce\": "); fprint_json_str(fp, st->session_nonce); fprintf(fp, ",\n");
    fprintf(fp, "  \"egress\": "); fprint_json_str(fp, cfg->selected_egress); fprintf(fp, ",\n");
    fprintf(fp, "  \"proxy\": "); fprint_json_str(fp, cfg->selected_proxy); fprintf(fp, ",\n");
    fprintf(fp, "  \"started_utc\": "); fprint_json_str(fp, st->started_utc); fprintf(fp, ",\n");
    fprintf(fp, "  \"ended_utc\": "); fprint_json_str(fp, st->ended_utc); fprintf(fp, ",\n");
    fprintf(fp, "  \"self_sid\": %d,\n", st->self_sid);
    fprintf(fp, "  \"ticks\": %lld,\n", st->tick);
    fprintf(fp, "  \"s2c_frames\": %llu,\n", (unsigned long long)st->s2c_total);
    fprintf(fp, "  \"c2s_frames\": %llu,\n", (unsigned long long)st->c2s_total);
    fprintf(fp, "  \"decode_errors\": %llu,\n", (unsigned long long)st->decode_errors);
    fprintf(fp, "  \"unknown_frames\": %llu,\n", (unsigned long long)st->unknown_frames);
    fprintf(fp, "  \"events_total\": %llu,\n", (unsigned long long)st->events_total);
    fprintf(fp, "  \"span_ms\": %lld,\n", (long long)st->span_ms);
    fprintf(fp, "  \"server_error\": "); fprint_json_str(fp, st->server_error); fprintf(fp, ",\n");
    fprintf(fp, "  \"server_error_count\": %llu,\n", (unsigned long long)st->server_error_count);
    fprintf(fp, "  \"captcha_gated\": %s,\n", cfg->captcha_gated ? "true" : "false");
    fprintf(fp, "  \"captcha_gate_count\": %d,\n", cfg->captcha_gate_count);
    fprintf(fp, "  \"token_refresh_rate_limited\": %s,\n",
            cfg->token_refresh_rate_limited ? "true" : "false");
    fprintf(fp, "  \"seek_error_body\": ");
    fprint_json_str(fp, cfg->last_seek_error_body);
    fprintf(fp, ",\n");
    fprintf(fp, "  \"client_version_id\": ");
    fprint_json_str(fp, cfg->client_version_id);
    fprintf(fp, ",\n");
    fprintf(fp, "  \"client_build\": ");
    fprint_json_str(fp, cfg->client_build);
    fprintf(fp, ",\n");
    fprintf(fp, "  \"client_meta_fallback\": %s,\n", cfg->client_meta_fallback ? "true" : "false");
    fprintf(fp, "  \"roster\": [");
    int first = 1;
    for (int i = 0; i < MAX_PEERS; i++) {
        const Peer *pp = &st->peers[i];
        if (pp->sid < 0 || !pp->seen) continue;
        fprintf(fp, "%s\n    {\"sid\": %d, \"player_id\": %d, \"join_tick\": %lld, "
                    "\"leave_tick\": %lld}",
                first ? "" : ",", pp->sid, pp->sid, pp->join_tick, pp->leave_tick);
        first = 0;
    }
    fprintf(fp, "\n  ],\n");
    fprintf(fp, "  \"units\": {\"pos\": \"m\", \"vel\": \"m/s\", "
                "\"yaw\": \"rad\", \"pitch\": \"rad\", \"hp\": \"hp\"}\n");
    fprintf(fp, "}\n");
    fclose(fp);
    log_msg("header sidecar written to %s", header_path);
}

static void write_summary(const KrConfig *cfg, KrState *st, const char *shard_path,
                          const char *peer_addr, const char *ws_url, const char *game_id) {
    char path[1024];
    if (cfg->summary_out && *cfg->summary_out) {
        snprintf(path, sizeof(path), "%s", cfg->summary_out);
    } else {
        snprintf(path, sizeof(path), "%s/summary_krunker.json", cfg->out_dir);
    }
    FILE *fp = fopen(path, "wb");
    if (!fp) {
        log_msg("cannot write summary %s", path);
        return;
    }
    fprintf(fp, "{\n");
    fprintf(fp, "  \"schema_version\": %d,\n", SHARD_SCHEMA_VERSION);
    fprintf(fp, "  \"title\": "); fprint_json_str(fp, cfg->title); fprintf(fp, ",\n");
    fprintf(fp, "  \"profile_id\": %d,\n", cfg->profile_id);
    fprintf(fp, "  \"ws_url\": "); fprint_json_str(fp, ws_url); fprintf(fp, ",\n");
    fprintf(fp, "  \"game_id\": "); fprint_json_str(fp, game_id); fprintf(fp, ",\n");
    fprintf(fp, "  \"target_game_id\": ");
    fprint_json_str(fp, cfg->target_game_id[0] ? cfg->target_game_id : (game_id ? game_id : ""));
    fprintf(fp, ",\n");
    fprintf(fp, "  \"match_id\": "); fprint_json_str(fp, st->match_id); fprintf(fp, ",\n");
    fprintf(fp, "  \"round_id\": "); fprint_json_str(fp, st->round_id); fprintf(fp, ",\n");
    fprintf(fp, "  \"room_id\": "); fprint_json_str(fp, st->room_id); fprintf(fp, ",\n");
    fprintf(fp, "  \"room\": "); fprint_json_str(fp, st->room_id); fprintf(fp, ",\n");
    fprintf(fp, "  \"map_index\": %d,\n", st->map_index);
    fprintf(fp, "  \"map_name\": "); fprint_json_str(fp, st->map_name); fprintf(fp, ",\n");
    fprintf(fp, "  \"region\": "); fprint_json_str(fp, cfg->region); fprintf(fp, ",\n");
    fprintf(fp, "  \"session_index\": %d,\n", cfg->session_index > 0 ? cfg->session_index : 1);
    fprintf(fp, "  \"span_ms\": %lld,\n", (long long)st->span_ms);
    fprintf(fp, "  \"room_occupancy_ms\": %lld,\n",
            (long long)(cfg->room_occupancy_ms + st->span_ms));
    fprintf(fp, "  \"end_reason\": "); fprint_json_str(fp, st->end_reason); fprintf(fp, ",\n");
    fprintf(fp, "  \"server_error\": "); fprint_json_str(fp, st->server_error); fprintf(fp, ",\n");
    fprintf(fp, "  \"sticky_fallback\": %s,\n", cfg->sticky_fallback ? "true" : "false");
    fprintf(fp, "  \"sticky_fallback_reason\": ");
    fprint_json_str(fp, cfg->sticky_fallback_reason);
    fprintf(fp, ",\n");
    fprintf(fp, "  \"shard_path\": "); fprint_json_str(fp, shard_path); fprintf(fp, ",\n");
    fprintf(fp, "  \"shard_bytes\": %zu,\n", st->shard.total_bytes);
    fprintf(fp, "  \"shard_segments\": %u,\n", st->shard.segments_opened);
    fprintf(fp, "  \"shard_records\": %llu,\n", (unsigned long long)st->shard.records);
    fprintf(fp, "  \"dropped_samples\": %llu,\n", (unsigned long long)st->shard.dropped);
    fprintf(fp, "  \"first_t_ms\": %lld,\n", (long long)st->first_t_ms);
    fprintf(fp, "  \"last_t_ms\": %lld,\n", (long long)st->last_t_ms);
    fprintf(fp, "  \"peer_addr\": "); fprint_json_str(fp, peer_addr); fprintf(fp, ",\n");
    fprintf(fp, "  \"local_addr\": "); fprint_json_str(fp, st->local_addr); fprintf(fp, ",\n");
    fprintf(fp, "  \"self_socket_id\": "); fprint_json_str(fp, st->self_socket_id); fprintf(fp, ",\n");
    fprintf(fp, "  \"self_sid\": %d,\n", st->self_sid);
    fprintf(fp, "  \"peer_count\": %d,\n", st->peer_count);
    fprintf(fp, "  \"s2c_frames\": %llu,\n", (unsigned long long)st->s2c_total);
    fprintf(fp, "  \"c2s_frames\": %llu,\n", (unsigned long long)st->c2s_total);
    fprintf(fp, "  \"decode_errors\": %llu,\n", (unsigned long long)st->decode_errors);
    fprintf(fp, "  \"kills_seen\": %llu,\n", (unsigned long long)st->kills_seen);
    fprintf(fp, "  \"policy_driven\": %llu,\n", (unsigned long long)st->policy_driven);
    fprintf(fp, "  \"ads_ticks\": %llu,\n", (unsigned long long)st->ads_ticks);
    fprintf(fp, "  \"damage_seen\": %llu,\n", (unsigned long long)st->damage_seen);
    {
        double rmin, rmed, rp95, rmax;
        compute_rtt_stats(st, &rmin, &rmed, &rp95, &rmax);
        double out_ping = (st->ping_ms >= 0.0)
                              ? st->ping_ms
                              : ((st->server_ping_ms > 0) ? (double)st->server_ping_ms : -1.0);
        fprintf(fp, "  \"ping_ms\": %.1f,\n", out_ping);
        fprintf(fp, "  \"ping_min_ms\": %.1f,\n", rmin);
        fprintf(fp, "  \"ping_median_ms\": %.1f,\n", rmed);
        fprintf(fp, "  \"ping_p95_ms\": %.1f,\n", rp95);
        fprintf(fp, "  \"ping_max_ms\": %.1f,\n", rmax);
        fprintf(fp, "  \"ping_samples\": %d,\n", st->rtt_sample_count);
        fprintf(fp, "  \"server_ping_ms\": %lld,\n", (long long)st->server_ping_ms);
        fprintf(fp, "  \"fps\": %.1f,\n", st->fps);
    }
    fprintf(fp, "  \"session_nonce\": "); fprint_json_str(fp, st->session_nonce); fprintf(fp, ",\n");
    fprintf(fp, "  \"captcha_gated\": %s,\n", cfg->captcha_gated ? "true" : "false");
    fprintf(fp, "  \"captcha_gate_count\": %d,\n", cfg->captcha_gate_count);
    fprintf(fp, "  \"token_refresh_rate_limited\": %s,\n",
            cfg->token_refresh_rate_limited ? "true" : "false");
    fprintf(fp, "  \"seek_error_body\": ");
    fprint_json_str(fp, cfg->last_seek_error_body);
    fprintf(fp, ",\n");
    fprintf(fp, "  \"client_version_id\": ");
    fprint_json_str(fp, cfg->client_version_id);
    fprintf(fp, ",\n");
    fprintf(fp, "  \"client_build\": ");
    fprint_json_str(fp, cfg->client_build);
    fprintf(fp, ",\n");
    fprintf(fp, "  \"client_meta_fallback\": %s,\n", cfg->client_meta_fallback ? "true" : "false");
    fprintf(fp, "  \"peer_addresses\": [");
    for (int i = 0; i < st->peer_addr_count; i++) {
        if (i) fputs(", ", fp);
        fprint_json_str(fp, st->peer_addrs[i]);
    }
    fprintf(fp, "]\n}\n");
    fclose(fp);
    log_msg("summary written to %s", path);
}

/* Standard base64 encoder with correct tail handling. 16 bytes must produce
 * 24 characters ("...==" for a 1 byte tail). A truncated encoder makes the
 * websocket server reject the handshake with HTTP 400 because
 * Sec-WebSocket-Key does not decode to 16 bytes. */
static void base64_encode(const uint8_t *data, size_t len, char *out, size_t cap) {
    static const char *tbl = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    size_t o = 0;
    size_t i = 0;
    while (i + 3 <= len && o + 4 < cap) {
        uint32_t v = ((uint32_t)data[i] << 16) | ((uint32_t)data[i + 1] << 8) | (uint32_t)data[i + 2];
        out[o++] = tbl[(v >> 18) & 0x3f];
        out[o++] = tbl[(v >> 12) & 0x3f];
        out[o++] = tbl[(v >> 6) & 0x3f];
        out[o++] = tbl[v & 0x3f];
        i += 3;
    }
    size_t rem = len - i;
    if (rem == 1 && o + 4 < cap) {
        uint32_t v = (uint32_t)data[i] << 16;
        out[o++] = tbl[(v >> 18) & 0x3f];
        out[o++] = tbl[(v >> 12) & 0x3f];
        out[o++] = '=';
        out[o++] = '=';
    } else if (rem == 2 && o + 4 < cap) {
        uint32_t v = ((uint32_t)data[i] << 16) | ((uint32_t)data[i + 1] << 8);
        out[o++] = tbl[(v >> 18) & 0x3f];
        out[o++] = tbl[(v >> 12) & 0x3f];
        out[o++] = tbl[(v >> 6) & 0x3f];
        out[o++] = '=';
    }
    out[o] = '\0';
}

static int ws_handshake(Transport *t, const char *host, const char *path, const char *origin,
                        const char *cookie) {
    uint8_t keybytes[16];
    urandom_bytes(keybytes, sizeof(keybytes));
    char key[32];
    base64_encode(keybytes, sizeof(keybytes), key, sizeof(key));

    /* Sec-WebSocket-Extensions (permessage-deflate) is intentionally omitted
     * because ws_read_single_frame does not implement RFC 7692 inflate. */
    char req[16384];
    char cookie_hdr[4200];
    cookie_hdr[0] = '\0';
    if (cookie && *cookie) {
        snprintf(cookie_hdr, sizeof(cookie_hdr), "Cookie: %s\r\n", cookie);
    }
    int n = snprintf(req, sizeof(req),
                     "GET %s HTTP/1.1\r\n"
                     "Host: %s\r\n"
                     "Upgrade: websocket\r\n"
                     "Connection: Upgrade\r\n"
                     "Sec-WebSocket-Key: %s\r\n"
                     "Sec-WebSocket-Version: 13\r\n"
                     "Origin: %s\r\n"
                     "Referer: %s/\r\n"
                     "Pragma: no-cache\r\n"
                     "Cache-Control: no-cache\r\n"
                     "Accept-Language: en-US,en;q=0.6\r\n"
                     "User-Agent: %s\r\n"
                     "%s"
                     "\r\n",
                     path, host, key, origin, origin, KR_CLIENT_UA, cookie_hdr);
    if (n <= 0 || (size_t)n >= sizeof(req)) return -1;
    if (getenv("KN_TRACE_WS")) {
        fprintf(stderr, "---- RAW WS REQUEST ----\n%s---- END ----\n", req);
    }
    if (transport_write(t, (const uint8_t *)req, (size_t)n) != 0) return -1;

    char line[1024];
    line[0] = '\0';
    int ln = transport_read_line(t, line, sizeof(line), 15000);
    if (ln <= 0 || strstr(line, " 101") == NULL) {
        if (ln < 0) {
            log_msg("WS upgrade rejected: transport read error/EOF (rc=%d)", ln);
            return -1;
        }
        char status_line[256];
        snprintf(status_line, sizeof(status_line), "%s", line[0] ? line : "(empty status line)");
        size_t clen = 0;
        for (;;) {
            line[0] = '\0';
            int hln = transport_read_line(t, line, sizeof(line), 2000);
            if (hln <= 0) break;
            if (strncasecmp(line, "content-length:", 15) == 0) {
                const char *v = line + 15;
                while (*v == ' ' || *v == '\t') v++;
                long parsed = strtol(v, NULL, 10);
                if (parsed > 0) clen = (size_t)parsed;
            }
        }
        char body[1024];
        body[0] = '\0';
        size_t to_read = (clen > 0 && clen < sizeof(body) - 1) ? clen : sizeof(body) - 1;
        size_t got = 0;
        while (got < to_read) {
            int br = transport_read(t, (uint8_t *)body + got, to_read - got, 1000);
            if (br <= 0) break;
            got += (size_t)br;
            if (clen > 0 && got >= clen) break;
        }
        body[got] = '\0';
        for (size_t i = 0; i < got; i++) {
            if (body[i] == '\r' || body[i] == '\n') body[i] = ' ';
        }
        log_msg("WS upgrade rejected: status='%s' body='%.512s'", status_line,
                got > 0 ? body : "(empty)");
        return -1;
    }
    int saw_upgrade = 0;
    int saw_conn = 0;
    int saw_accept = 0;
    while (1) {
        ln = transport_read_line(t, line, sizeof(line), 5000);
        if (ln < 0) {
            log_msg("WS upgrade EOF/error while reading headers");
            return -1;
        }
        if (ln == 0 || line[0] == '\0') break;
        char lower[1024];
        size_t li = 0;
        for (; line[li] && li + 1 < sizeof(lower); li++) {
            lower[li] = (char)tolower((unsigned char)line[li]);
        }
        lower[li] = '\0';
        if (strncmp(lower, "upgrade:", 8) == 0 && strstr(lower + 8, "websocket") != NULL) {
            saw_upgrade = 1;
        } else if (strncmp(lower, "connection:", 11) == 0 && strstr(lower + 11, "upgrade") != NULL) {
            saw_conn = 1;
        } else if (strncmp(lower, "sec-websocket-accept:", 21) == 0) {
            const char *v = line + 21;
            while (*v == ' ' || *v == '\t') v++;
            if (*v != '\0') saw_accept = 1;
        }
    }
    if (!saw_upgrade || !saw_conn || !saw_accept) {
        log_msg("WS upgrade missing required headers (upgrade=%d conn=%d accept=%d)",
                saw_upgrade, saw_conn, saw_accept);
        return -1;
    }
    return 0;
}

/* Run the public krunker.io matchmaker chain and fill in the results.
 *
 * Returns 0 on success. The matchmaker is rate limited per egress IP and
 * per account: it answers {"error":"TooManyIPs"} or {"error":"Socket Error"}
 * when the shared proxy IP is busy, so we retry with a backoff and a FRESH
 * validationToken each time.
 *
 * out_game_id  : the game id, e.g. "SV:ldw3z"
 * out_lobby    : the lobby host to dial
 * out_client_id: the client key the lobby expects
 */
static void url_extract_host(const char *url, char *out, size_t cap) {
    if (!out || cap == 0) return;
    out[0] = '\0';
    if (!url || !*url) return;
    const char *rest = url;
    if (strncmp(rest, "http://", 7) == 0) rest += 7;
    else if (strncmp(rest, "https://", 8) == 0) rest += 8;
    const char *at = strrchr(rest, '@');
    const char *slash = strchr(rest, '/');
    if (at && (!slash || at < slash)) rest = at + 1;
    const char *end = slash ? slash : rest + strlen(rest);
    const char *colon = NULL;
    for (const char *p = rest; p < end; p++) {
        if (*p == ':') colon = p;
    }
    size_t n = colon ? (size_t)(colon - rest) : (size_t)(end - rest);
    if (n >= cap) n = cap - 1;
    memcpy(out, rest, n);
    out[n] = '\0';
}

static const char *session_cookie_for_host(const KrConfig *cfg, const char *host) {
    if (!cfg || !host || !*host) return NULL;
    if (strcmp(host, "matchmaker.krunker.io") == 0 ||
        strncmp(host, "matchmaker.", 11) == 0) {
        return cfg->matchmaker_cookie[0] ? cfg->matchmaker_cookie : NULL;
    }
    size_t hlen = strlen(host);
    if (strcmp(host, "krunker.io") == 0 ||
        (hlen > 11 && strcmp(host + hlen - 11, ".krunker.io") == 0)) {
        return cfg->session_cookie[0] ? cfg->session_cookie : NULL;
    }
    return cfg->matchmaker_cookie[0] ? cfg->matchmaker_cookie : NULL;
}

static void add_session_cookie_header(const KrConfig *cfg, const char *url_or_host,
                                      int is_url, HttpExtraHeaders *extra) {
    if (!cfg || !url_or_host || !extra) return;
    char host[256];
    if (is_url) {
        url_extract_host(url_or_host, host, sizeof(host));
    } else {
        snprintf(host, sizeof(host), "%s", url_or_host);
    }
    const char *cookie = session_cookie_for_host(cfg, host);
    if (cookie && *cookie) {
        char line[4200];
        snprintf(line, sizeof(line), "Cookie: %s\r\n", cookie);
        http_extra_add(extra, line);
    }
}

static int load_session_file(KrConfig *cfg, const char *path) {
    if (!cfg || !path || !*path) return -1;
    FILE *fp = fopen(path, "rb");
    if (!fp) return -1;

    char line[8192];
    while (fgets(line, sizeof(line), fp) != NULL) {
        size_t len = strlen(line);
        while (len > 0 && (line[len - 1] == '\n' || line[len - 1] == '\r' ||
                           line[len - 1] == ' ' || line[len - 1] == '\t')) {
            line[--len] = '\0';
        }
        char *p = line;
        while (*p == ' ' || *p == '\t') p++;
        if (*p == '\0' || *p == '#') continue;
        char *eq = strchr(p, '=');
        if (!eq) continue;
        *eq = '\0';
        char *key = p;
        size_t klen = strlen(key);
        while (klen > 0 && (key[klen - 1] == ' ' || key[klen - 1] == '\t')) {
            key[--klen] = '\0';
        }
        char *val = eq + 1;
        while (*val == ' ' || *val == '\t') val++;
        size_t vlen = strlen(val);
        if (vlen >= 2 && ((val[0] == '"' && val[vlen - 1] == '"') ||
                          (val[0] == '\'' && val[vlen - 1] == '\''))) {
            val[vlen - 1] = '\0';
            val++;
        }

        if (strcmp(key, "COOKIE") == 0) {
            snprintf(cfg->session_cookie, sizeof(cfg->session_cookie), "%s", val);
        } else if (strcmp(key, "MATCHMAKER_COOKIE") == 0) {
            snprintf(cfg->matchmaker_cookie, sizeof(cfg->matchmaker_cookie), "%s", val);
        } else if (strcmp(key, "ACCESS_TOKEN") == 0) {
            if (!(cfg->cli_set_mask & KR_CLI_SET_ACCESS_TOKEN))
                snprintf(cfg->access_token, sizeof(cfg->access_token), "%s", val);
        } else if (strcmp(key, "VALIDATION_TOKEN") == 0) {
            if (!(cfg->cli_set_mask & KR_CLI_SET_VALIDATION_TOKEN))
                snprintf(cfg->validation_token, sizeof(cfg->validation_token), "%s", val);
        } else if (strcmp(key, "CAPTCHA_TOKEN") == 0) {
            if (!(cfg->cli_set_mask & KR_CLI_SET_CAPTCHA_TOKEN))
                snprintf(cfg->captcha_token, sizeof(cfg->captcha_token), "%s", val);
        } else if (strcmp(key, "CLIENT_KEY") == 0) {
            snprintf(cfg->session_client_key, sizeof(cfg->session_client_key), "%s", val);
            if (!cfg->client_id[0])
                snprintf(cfg->client_id, sizeof(cfg->client_id), "%s", val);
        } else if (strcmp(key, "DATA_QUERY") == 0) {
            if (!(cfg->cli_set_mask & KR_CLI_SET_DATA_QUERY))
                snprintf(cfg->data_query, sizeof(cfg->data_query), "%s", val);
        } else if (strcmp(key, "CLIENT_VERSION_ID") == 0) {
            snprintf(cfg->client_version_id, sizeof(cfg->client_version_id), "%s", val);
        } else if (strcmp(key, "CLIENT_BUILD") == 0) {
            snprintf(cfg->client_build, sizeof(cfg->client_build), "%s", val);
        } else if (strcmp(key, "EGRESS_HINT") == 0) {
            snprintf(cfg->egress_hint, sizeof(cfg->egress_hint), "%s", val);
        } else if (strcmp(key, "REGION") == 0) {
            if (!(cfg->cli_set_mask & KR_CLI_SET_REGION))
                snprintf(cfg->region, sizeof(cfg->region), "%s", val);
        }
    }
    fclose(fp);
    cfg->session_loaded = 1;
    if (path != cfg->session_file) {
        snprintf(cfg->session_file, sizeof(cfg->session_file), "%s", path);
    }
    log_msg("session: loaded %s (cookie=%zuB matchmaker_cookie=%zuB access_token=%zuB "
            "validation_token=%zuB captcha_token=%zuB client_key=%zuB data_query=%zuB "
            "version_id=%s build=%s egress_hint=%s)",
            path, strlen(cfg->session_cookie), strlen(cfg->matchmaker_cookie),
            strlen(cfg->access_token), strlen(cfg->validation_token),
            strlen(cfg->captcha_token), strlen(cfg->session_client_key),
            strlen(cfg->data_query),
            cfg->client_version_id[0] ? cfg->client_version_id : "(unset)",
            cfg->client_build[0] ? cfg->client_build : "(unset)",
            cfg->egress_hint[0] ? cfg->egress_hint : "(unset)");
    return 0;
}

/* Write the current session values back to the session file so the next
 * run starts from fresh tokens instead of the stale ones it had. The
 * cookies stay as they are: a clearance cookie is bound to a browser
 * egress IP and is not ours to mint. */
static int save_session_file(const KrConfig *cfg) {
    if (!cfg || !cfg->session_file[0]) return -1;
    char tmp[600];
    snprintf(tmp, sizeof(tmp), "%s.tmp", cfg->session_file);
    /* The temp file holds credentials, so it is created with the final
     * permissions instead of getting them afterwards: an open file is
     * readable by anyone until chmod runs, and a crash in between leaves
     * it that way. umask only removes bits, it cannot add them. */
    int fd = open(tmp, O_WRONLY | O_CREAT | O_TRUNC, 0600);
    if (fd < 0) {
        log_msg("session: cannot create %s: %s", tmp, strerror(errno));
        return -1;
    }
    FILE *fp = fdopen(fd, "wb");
    if (!fp) {
        close(fd);
        unlink(tmp);
        return -1;
    }
    fprintf(fp, "# kn_krunker session file. Tokens rotate, cookies do not.\n");
    fprintf(fp, "COOKIE=\"%s\"\n", cfg->session_cookie);
    fprintf(fp, "MATCHMAKER_COOKIE=\"%s\"\n", cfg->matchmaker_cookie);
    fprintf(fp, "ACCESS_TOKEN=\"%s\"\n", cfg->access_token);
    fprintf(fp, "VALIDATION_TOKEN=\"%s\"\n", cfg->validation_token);
    fprintf(fp, "CLIENT_KEY=\"%s\"\n", cfg->session_client_key);
    fprintf(fp, "DATA_QUERY='%s'\n", cfg->data_query);
    fprintf(fp, "CLIENT_VERSION_ID=\"%s\"\n", cfg->client_version_id);
    fprintf(fp, "CLIENT_BUILD=\"%s\"\n", cfg->client_build);
    fprintf(fp, "EGRESS_HINT=\"%s\"\n", cfg->egress_hint);
    fprintf(fp, "REGION=\"%s\"\n", cfg->region);
    if (fflush(fp) != 0) {
        fclose(fp);
        unlink(tmp);
        return -1;
    }
    if (fsync(fileno(fp)) != 0) {
        fclose(fp);
        unlink(tmp);
        return -1;
    }
    fclose(fp);
    /* The live file is replaced by a rename, never truncated in place: a
     * crash mid-write leaves the old file whole, so the next run still has
     * usable tokens. */
    if (rename(tmp, cfg->session_file) != 0) {
        unlink(tmp);
        return -1;
    }
    chmod(cfg->session_file, 0600);
    log_msg("session: wrote %s (access_token=%zuB validation_token=%zuB)",
            cfg->session_file, strlen(cfg->access_token), strlen(cfg->validation_token));
    return 0;
}

/* Print a URL with the credential query parameters masked. The
 * validationToken and the accessToken are in the query string, so printing
 * the raw URL would publish a live credential to the terminal. */
static void print_url_redacted(const char *url) {
    if (!url) {
        printf("(null)\n");
        return;
    }
    static const char *const masked[] = {"validationToken", "accessToken", "captchaToken"};
    const char *p = url;
    while (*p) {
        const char *amp = strchr(p, '&');
        size_t seglen = amp ? (size_t)(amp - p) : strlen(p);
        /* The first query parameter has no '&' before it, so the match
         * must not depend on one. */
        int is_masked = 0;
        for (size_t i = 0; i < sizeof(masked) / sizeof(masked[0]); i++) {
            size_t klen = strlen(masked[i]);
            if (seglen > klen && strncmp(p, masked[i], klen) == 0 && p[klen] == '=') {
                is_masked = 1;
                break;
            }
        }
        if (is_masked) {
            const char *eq = strchr(p, '=');
            size_t vlen = (eq && amp) ? (size_t)(amp - eq - 1) : strlen(eq ? eq + 1 : "");
            printf("%.*s=<redacted:%zuB>", (int)(eq - p), p, vlen);
        } else {
            printf("%.*s", (int)seglen, p);
        }
        if (!amp) break;
        printf("&");
        p = amp + 1;
    }
    printf("\n");
}

/* Print a request header block for the dry run without leaking a
 * credential: the header names stay visible, the values become a length.
 * A dry run exists to prove the headers are right, not to publish the
 * session cookies and the bearer token to the terminal and the log. */
static void print_headers_redacted(const HttpExtraHeaders *extra) {
    printf("User-Agent: kn_krunker/1\n");
    printf("Accept: application/json\n");
    if (!extra || !extra->len) return;
    const char *p = extra->buf;
    while (*p) {
        const char *eol = strstr(p, "\r\n");
        if (!eol) break;
        size_t linelen = (size_t)(eol - p);
        const char *colon = memchr(p, ':', linelen);
        if (!colon) {
            p = eol + 2;
            continue;
        }
        size_t namelen = (size_t)(colon - p);
        const char *vstart = colon + 1;
        while (vstart < eol && (*vstart == ' ' || *vstart == '\t')) vstart++;
        size_t vlen = (size_t)(eol - vstart);
        if (namelen == 6 && strncasecmp(p, "Cookie", 6) == 0) {
            printf("Cookie: <redacted:%zuB>\n", vlen);
        } else if (namelen == 13 && strncasecmp(p, "Authorization", 13) == 0) {
            const char *sp = memchr(vstart, ' ', vlen);
            if (sp) {
                size_t blen = vlen - (size_t)(sp - vstart) - 1;
                printf("Authorization: %.*s <redacted:%zuB>\n", (int)(sp - vstart), vstart, blen);
            } else {
                printf("Authorization: <redacted:%zuB>\n", vlen);
            }
        } else {
            printf("%.*s: %.*s\n", (int)namelen, p, (int)vlen, vstart);
        }
        p = eol + 2;
    }
}

/* Build a seek-game URL with optional target game, validationToken,
 * dataQuery, single-use captchaToken, and accessToken. */
static size_t kr_build_seek_game_url(const char *base, const char *region,
                                     const char *target_game_id, const char *validation_token,
                                     const char *data_query, const char *captcha_token,
                                     const char *access_token, char *out_url, size_t out_cap) {
    if (!out_url || out_cap == 0) return 0;
    const char *b = (base && *base) ? base : "https://matchmaker.krunker.io";
    const char *r = (region && *region) ? region : "us-nj";
    int n = snprintf(out_url, out_cap,
                     "%s/seek-game?hostname=krunker.io&region=%s&autoChangeGame=false", b, r);
    if (n < 0) {
        out_url[0] = '\0';
        return 0;
    }
    size_t ulen = (size_t)n;
    if (ulen >= out_cap) ulen = out_cap - 1;
    if (target_game_id && target_game_id[0] && ulen + 1 < out_cap) {
        char genc[256];
        url_encode(target_game_id, genc, sizeof(genc));
        /* Live matchmaker.krunker.io expects "game=<ID>" (per kr_app_bg.wat);
         * local kr-server checks "gameId=<ID>". Send both for full compatibility. */
        int gn = snprintf(out_url + ulen, out_cap - ulen, "&game=%s&gameId=%s", genc, genc);
        if (gn > 0) ulen = (ulen + (size_t)gn < out_cap) ? ulen + (size_t)gn : out_cap - 1;
    }
    if (validation_token && ulen + 1 < out_cap) {
        char enc[4096];
        url_encode(validation_token, enc, sizeof(enc));
        int vn = snprintf(out_url + ulen, out_cap - ulen, "&validationToken=%s", enc);
        if (vn > 0) ulen = (ulen + (size_t)vn < out_cap) ? ulen + (size_t)vn : out_cap - 1;
    }
    if (data_query && ulen + 1 < out_cap) {
        char enc[512];
        url_encode(data_query, enc, sizeof(enc));
        int dn = snprintf(out_url + ulen, out_cap - ulen, "&dataQuery=%s", enc);
        if (dn > 0) ulen = (ulen + (size_t)dn < out_cap) ? ulen + (size_t)dn : out_cap - 1;
    }
    if (captcha_token && captcha_token[0] && ulen + 1 < out_cap) {
        char enc[6144];
        url_encode(captcha_token, enc, sizeof(enc));
        int cn = snprintf(out_url + ulen, out_cap - ulen, "&captchaToken=%s", enc);
        if (cn > 0) ulen = (ulen + (size_t)cn < out_cap) ? ulen + (size_t)cn : out_cap - 1;
    }
    if (access_token && ulen + 1 < out_cap) {
        char enc[4096];
        url_encode(access_token, enc, sizeof(enc));
        int an = snprintf(out_url + ulen, out_cap - ulen, "&accessToken=%s", enc);
        if (an > 0) ulen = (ulen + (size_t)an < out_cap) ? ulen + (size_t)an : out_cap - 1;
    }
    return ulen;
}

/* Fetch a fresh single-use captchaToken (and optional validationToken and
 * accessToken) by invoking --captcha-bridge PATH. Accepts either a raw token
 * on stdout or a JSON object containing "captchaToken". */
static int kr_captcha_bridge_fetch(KrConfig *cfg, char *out_tok, size_t out_cap) {
    if (!cfg || !cfg->captcha_bridge[0] || !out_tok || out_cap == 0) return -1;
    out_tok[0] = '\0';
    FILE *fp = popen(cfg->captcha_bridge, "r");
    if (!fp) {
        log_msg("captcha-bridge: popen failed for %s: %s", cfg->captcha_bridge, strerror(errno));
        return -1;
    }
    char buf[16384];
    size_t used = 0;
    while (used + 1 < sizeof(buf)) {
        size_t got = fread(buf + used, 1, sizeof(buf) - 1 - used, fp);
        if (got == 0) break;
        used += got;
    }
    buf[used] = '\0';
    int prc = pclose(fp);
    if (prc != 0) {
        log_msg("captcha-bridge: %s exited with status %d", cfg->captcha_bridge, prc);
        return -1;
    }
    while (used > 0 && (buf[used - 1] == '\n' || buf[used - 1] == '\r' ||
                        buf[used - 1] == ' ' || buf[used - 1] == '\t')) {
        buf[--used] = '\0';
    }
    char *start = buf;
    while (*start == ' ' || *start == '\t' || *start == '\r' || *start == '\n') start++;
    if (!*start) {
        log_msg("captcha-bridge: %s returned empty output", cfg->captcha_bridge);
        return -1;
    }
    if (*start == '{') {
        if (json_str(start, "captchaToken", out_tok, out_cap) != 0 || !out_tok[0]) {
            log_msg("captcha-bridge: JSON output missing captchaToken");
            return -1;
        }
        char vt[4096];
        if (json_str(start, "validationToken", vt, sizeof(vt)) == 0 && vt[0]) {
            snprintf(cfg->validation_token, sizeof(cfg->validation_token), "%s", vt);
        }
        char at[2048];
        if (json_str(start, "accessToken", at, sizeof(at)) == 0 && at[0]) {
            snprintf(cfg->access_token, sizeof(cfg->access_token), "%s", at);
        }
    } else {
        size_t slen = strlen(start);
        if (slen >= out_cap) {
            log_msg("captcha-bridge: token too large (%zuB >= %zuB)", slen, out_cap);
            return -1;
        }
        memcpy(out_tok, start, slen + 1);
    }
    log_msg("captcha-bridge: fetched fresh captchaToken (%zuB)", strlen(out_tok));
    return 0;
}

/* Redact credentials from a proxy URL so user:pass@ never lands in logs. */
static void kr_redact_proxy_url(const char *url, char *out, size_t cap) {
    if (!out || cap == 0) return;
    if (!url || !*url) {
        snprintf(out, cap, "(none)");
        return;
    }
    const char *scheme_end = strstr(url, "://");
    const char *auth_start = scheme_end ? scheme_end + 3 : url;
    const char *at = strchr(auth_start, '@');
    if (!at) {
        snprintf(out, cap, "%s", url);
        return;
    }
    size_t prefix_len = (size_t)(auth_start - url);
    if (prefix_len >= cap) prefix_len = cap - 1;
    memcpy(out, url, prefix_len);
    int n = snprintf(out + prefix_len, cap - prefix_len, "<redacted>@%s", at + 1);
    if (n < 0) out[prefix_len] = '\0';
}

/* Resolve effective egress mode (warp or direct).
 * Explicit --egress-mode wins over session file EGRESS_HINT. When no override
 * is passed and a proxy or warp pool is configured, default to warp so the
 * fleet never collapses silently onto one direct IP. Refuse conflicting
 * EGRESS_HINT values because clearance cookies are bound to the egress IP
 * that minted them. */
static int kr_resolve_egress_mode(KrConfig *cfg, char *err_buf, size_t err_cap) {
    int proxy_cfg = ((cfg->use_proxy && cfg->proxy_url && cfg->proxy_url[0]) ||
                     cfg->warp_pool_enabled)
                        ? 1
                        : 0;
    const char *effective = NULL;
    if (cfg->egress_mode[0]) {
        if (strcasecmp(cfg->egress_mode, "warp") == 0) {
            effective = "warp";
        } else if (strcasecmp(cfg->egress_mode, "direct") == 0) {
            effective = "direct";
        } else {
            if (err_buf && err_cap)
                snprintf(err_buf, err_cap, "invalid --egress-mode '%s' (expected warp or direct)",
                         cfg->egress_mode);
            return -1;
        }
    } else if (proxy_cfg) {
        effective = "warp";
    } else {
        effective = "direct";
    }

    if (cfg->session_loaded && cfg->egress_hint[0]) {
        int hint_direct = (strcasecmp(cfg->egress_hint, "direct") == 0);
        int hint_warp = (strcasecmp(cfg->egress_hint, "warp") == 0);
        int eff_direct = (strcmp(effective, "direct") == 0);
        int eff_warp = (strcmp(effective, "warp") == 0);
        if ((hint_direct && eff_warp) || (hint_warp && eff_direct)) {
            if (err_buf && err_cap) {
                snprintf(err_buf, err_cap,
                         "egress conflict: session_file EGRESS_HINT=%s conflicts with effective "
                         "egress mode=%s; the clearance cookie is bound to the egress that minted "
                         "it and will not validate elsewhere",
                         cfg->egress_hint, effective);
            }
            return -1;
        }
    }

    if (strcmp(effective, "warp") == 0) {
        if (!proxy_cfg) {
            if (err_buf && err_cap)
                snprintf(err_buf, err_cap,
                         "--egress-mode warp requires --proxy with --use-proxy or --warp-pool");
            return -1;
        }
        snprintf(cfg->egress_mode, sizeof(cfg->egress_mode), "warp");
    } else {
        snprintf(cfg->egress_mode, sizeof(cfg->egress_mode), "direct");
        cfg->use_proxy = 0;
        cfg->proxy_url = NULL;
        cfg->warp_pool_enabled = 0;
        snprintf(cfg->selected_proxy, sizeof(cfg->selected_proxy), "direct");
        snprintf(cfg->selected_egress, sizeof(cfg->selected_egress), "direct");
    }
    return 0;
}

/* ------------------------------------------------------------------ */
/* Dry run                                                             */
/* ------------------------------------------------------------------ */

/* --dry-run proves the session values work without touching a game
 * server: it runs the token request and the seek-game request, prints the
 * resolved request headers and the response status and body, and never
 * opens the game WebSocket. */
static int run_dry_run(KrConfig *cfg) {
    const char *base = (cfg->http_base && *cfg->http_base) ? cfg->http_base
                                                           : "https://matchmaker.krunker.io";
    const char *proxy = (cfg->use_proxy && cfg->proxy_url && *cfg->proxy_url) ? cfg->proxy_url
                                                                            : NULL;

    log_msg("dry-run: egress mode=%s proxy=%s session_file=%s",
            (cfg->use_proxy || cfg->warp_pool_enabled) ? "proxy" : "direct",
            proxy ? proxy : "(none)", cfg->session_file[0] ? cfg->session_file : "(none)");

    /* Step 1: the validation ticket. */
    char turl[600];
    snprintf(turl, sizeof(turl), "%s/generate-token", base);
    HttpExtraHeaders textra;
    memset(&textra, 0, sizeof(textra));
    add_session_cookie_header(cfg, turl, 1, &textra);
    HttpResp thr;
    memset(&thr, 0, sizeof(thr));
    printf("=== dry-run: GET ===\n");
    print_url_redacted(turl);
    print_headers_redacted(textra.len ? &textra : NULL);
    int trc = http_get_ex(turl, proxy, textra.len ? &textra : NULL, &thr);
    if (trc != 0) {
        printf("--- transport error ---\nrequest failed (no response)\n");
        log_msg("dry-run: generate-token request failed");
        return 2;
    }
    printf("--- response ---\nstatus=%d\nbody=%s\n", thr.status, thr.body);
    if (thr.status == 200) {
        snprintf(cfg->validation_token, sizeof(cfg->validation_token), "%s", thr.body);
        char *nl = strpbrk(cfg->validation_token, "\r\n");
        if (nl) *nl = '\0';
        log_msg("dry-run: validationToken acquired (%zuB)", strlen(cfg->validation_token));
        if (cfg->session_file[0]) (void)save_session_file(cfg);
    } else {
        log_msg("dry-run: generate-token failed (status %d)", thr.status);
    }

    /* Step 2: seek-game with the session values. */
    char captcha_tok[4096];
    captcha_tok[0] = '\0';
    if (cfg->captcha_bridge[0]) {
        (void)kr_captcha_bridge_fetch(cfg, captcha_tok, sizeof(captcha_tok));
    } else if (cfg->captcha_token[0]) {
        snprintf(captcha_tok, sizeof(captcha_tok), "%s", cfg->captcha_token);
        cfg->captcha_token[0] = '\0';
    }
    log_msg("dry-run: seek-game captchaToken=%s (%zuB)",
            captcha_tok[0] ? "present" : "absent", strlen(captcha_tok));
    char url[8192];
    (void)kr_build_seek_game_url(base, cfg->region, NULL, cfg->validation_token,
                                 cfg->data_query, captcha_tok, cfg->access_token,
                                 url, sizeof(url));
    HttpExtraHeaders extra;
    memset(&extra, 0, sizeof(extra));
    add_session_cookie_header(cfg, base, 1, &extra);
    if (cfg->access_token[0]) {
        char line[4096];
        snprintf(line, sizeof(line), "Authorization: Bearer %s\r\n", cfg->access_token);
        http_extra_add(&extra, line);
    }
    printf("=== dry-run: GET ===\n");
    print_url_redacted(url);
    print_headers_redacted(extra.len ? &extra : NULL);
    HttpResp hr;
    memset(&hr, 0, sizeof(hr));
    int hrc = http_get_ex(url, proxy, extra.len ? &extra : NULL, &hr);
    if (hrc != 0) {
        printf("--- transport error ---\nrequest failed (no response)\n");
        log_msg("dry-run: seek-game request failed");
        return 2;
    }
    printf("--- response ---\nstatus=%d\nbody=%s\n", hr.status, hr.body);
    KrLobbyMeta meta;
    memset(&meta, 0, sizeof(meta));
    if (hr.status == 200 && kr_parse_seek_lobby_meta(hr.body, &meta) == 0) {
        printf("--- lobby ---\ngame_id=%s\nhost=%s\nport=%d\nws_port=%d\npath=%s\n",
               meta.game_id, meta.host, meta.port, meta.ws_port, meta.path);
        log_msg("dry-run: seek-game accepted (game_id=%s host=%s)", meta.game_id, meta.host);
    } else {
        char red[1024];
        kr_redact_body(hr.body, red, sizeof(red));
        log_msg("dry-run: seek-game rejected (status %d body=%s)", hr.status, red);
    }
    printf("captcha_gated=%d\n", cfg->captcha_gated);
    printf("dry_run_ok=%d\n", (hr.status == 200) ? 1 : 0);
    return 0;
}

static int64_t backoff_with_jitter_ms(int base_s, int attempt, int cap_s) {
    int exp_s = base_s;
    for (int i = 0; i < attempt && exp_s < cap_s; i++) {
        if (exp_s > cap_s / 2) {
            exp_s = cap_s;
            break;
        }
        exp_s *= 2;
    }
    if (exp_s > cap_s) exp_s = cap_s;
    uint8_t rbyte = 0;
    urandom_bytes(&rbyte, 1);
    int64_t base_ms = (int64_t)exp_s * 1000;
    int64_t jitter_ms = (base_ms * (int64_t)rbyte) / 512; /* 0..50% jitter */
    return base_ms + jitter_ms;
}

static void sleep_ms(int64_t ms) {
    if (ms <= 0) return;
    struct timespec ts;
    ts.tv_sec = (time_t)(ms / 1000);
    ts.tv_nsec = (long)((ms % 1000) * 1000000L);
    nanosleep(&ts, NULL);
}

static int refresh_public_tokens(KrConfig *cfg) {
    int rate_limited = 0;
    int got_access = 0;
    int got_valid = 0;

    char cbase[512];
    snprintf(cbase, sizeof(cbase), "%s",
             cfg->crucible_base[0] ? cfg->crucible_base : "https://crucible.frvr.com");
    char lurl[600];
    snprintf(lurl, sizeof(lurl), "%s/v1/auth/login", cbase);
    HttpResp lhr;
    memset(&lhr, 0, sizeof(lhr));
    if (http_post_json(lurl, cfg->use_proxy ? cfg->proxy_url : NULL,
                       "{\"platform\":\"anonymous\"}", "https://krunker.io", &lhr) == 0 &&
        (lhr.status == 200 || lhr.status == 201) &&
        json_str(lhr.body, "accessToken", cfg->access_token, sizeof(cfg->access_token)) == 0) {
        got_access = 1;
        log_msg("token-refresh: crucible anonymous accessToken acquired (%zuB)",
                strlen(cfg->access_token));
    } else {
        if (lhr.status == 429) rate_limited = 1;
        log_msg("token-refresh: crucible login failed (status %d)", lhr.status);
    }

    if (rate_limited) {
        cfg->token_refresh_rate_limited = 1;
        log_msg("token-refresh: rate limited (HTTP 429), skipping generate-token");
        return 429;
    }

    char turl[600];
    snprintf(turl, sizeof(turl), "%s/generate-token",
             cfg->http_base ? cfg->http_base : "https://matchmaker.krunker.io");
    HttpExtraHeaders textra;
    memset(&textra, 0, sizeof(textra));
    add_session_cookie_header(cfg, turl, 1, &textra);
    HttpResp thr;
    memset(&thr, 0, sizeof(thr));
    if (http_get_ex(turl, cfg->use_proxy ? cfg->proxy_url : NULL, textra.len ? &textra : NULL,
                    &thr) == 0 &&
        thr.status == 200) {
        snprintf(cfg->validation_token, sizeof(cfg->validation_token), "%s", thr.body);
        char *nl = strpbrk(cfg->validation_token, "\r\n");
        if (nl) *nl = '\0';
        got_valid = 1;
        log_msg("token-refresh: validationToken acquired (%zuB)", strlen(cfg->validation_token));
    } else {
        if (thr.status == 429) rate_limited = 1;
        log_msg("token-refresh: generate-token failed (status %d)", thr.status);
    }

    if (rate_limited) {
        cfg->token_refresh_rate_limited = 1;
        return 429;
    }
    if (got_access && got_valid) {
        cfg->token_refresh_rate_limited = 0;
        return 0;
    }
    return -1;
}

static int seek_resp_is_custom(const char *body) {
    if (!body || !*body) return 0;
    if (strstr(body, "\"custom\":true") || strstr(body, "\"custom\": true") ||
        strstr(body, "\"isCustom\":true") || strstr(body, "\"isCustom\": true") ||
        strstr(body, "\"cs\":1") || strstr(body, "\"cs\": 1") ||
        strstr(body, "\"cs\":true") || strstr(body, "\"cs\": true")) {
        return 1;
    }
    return 0;
}

/* Load and cache the live client metadata (HTML build/version, main JS bundle,
 * and live matchmaker version id from /game-list). Falls back to
 * KR_FALLBACK_VERSION_ID when extraction fails. */
static void kr_load_client_meta(KrConfig *cfg) {
    if (!g_client_meta.loaded) {
        memset(&g_client_meta, 0, sizeof(g_client_meta));
        g_client_meta.loaded = 1;
        if (cfg->client_version_id[0]) {
            snprintf(g_client_meta.version_id, sizeof(g_client_meta.version_id), "%s",
                     cfg->client_version_id);
        }
        if (cfg->client_build[0]) {
            snprintf(g_client_meta.client_build, sizeof(g_client_meta.client_build), "%s",
                     cfg->client_build);
        }
        if (cfg->session_client_key[0]) {
            snprintf(g_client_meta.client_key, sizeof(g_client_meta.client_key), "%s",
                     cfg->session_client_key);
        }
        if (g_client_meta.version_id[0]) {
            log_msg("client-meta: using session version_id=%s build=%s",
                    g_client_meta.version_id,
                    g_client_meta.client_build[0] ? g_client_meta.client_build : "(unset)");
        } else {
            const char *proxy = (cfg->use_proxy && cfg->proxy_url && *cfg->proxy_url)
                                    ? cfg->proxy_url
                                    : NULL;

            /* Step 1: fetch krunker.io HTML to read build tag, version, and main JS bundle URL. */
            char *html = NULL;
            size_t html_len = 0;
            int html_status = 0;
            if (http_get_dyn("https://krunker.io/", proxy,
                             session_cookie_for_host(cfg, "krunker.io"), &html, &html_len,
                             &html_status, 512u * 1024u) == 0 &&
                html_status == 200 && html) {
                kr_extract_html_meta(html, g_client_meta.client_build,
                                     sizeof(g_client_meta.client_build),
                                     g_client_meta.client_version,
                                     sizeof(g_client_meta.client_version), g_client_meta.bundle_url,
                                     sizeof(g_client_meta.bundle_url));
                log_msg("client-meta: html status=%d bytes=%zu build=%s version=%s bundle=%s",
                        html_status, html_len,
                        g_client_meta.client_build[0] ? g_client_meta.client_build : "(none)",
                        g_client_meta.client_version[0] ? g_client_meta.client_version : "(none)",
                        g_client_meta.bundle_url[0] ? g_client_meta.bundle_url : "(none)");
                free(html);
            } else {
                log_msg("client-meta: krunker.io HTML fetch failed (status=%d)", html_status);
                free(html);
            }

            /* Step 2: fetch referenced JS bundle if present (best-effort; live build
             * loads its app code from loader-*.mjs + wasm). */
            if (g_client_meta.bundle_url[0]) {
                char *js = NULL;
                size_t js_len = 0;
                int js_status = 0;
                if (http_get_dyn(g_client_meta.bundle_url, proxy,
                                 session_cookie_for_host(cfg, "krunker.io"), &js, &js_len,
                                 &js_status, 512u * 1024u) == 0 &&
                    js_status == 200 && js) {
                    log_msg("client-meta: bundle status=%d bytes=%zu", js_status, js_len);
                    (void)kr_extract_version_from_gamelist(js, g_client_meta.version_id,
                                                           sizeof(g_client_meta.version_id));
                    free(js);
                } else {
                    free(js);
                }
            }

            /* Step 3: fetch live /game-list from matchmaker to extract the active "v" id. */
            if (!g_client_meta.version_id[0]) {
                char gl_url[600];
                snprintf(gl_url, sizeof(gl_url), "%s/game-list?hostname=krunker.io",
                         (cfg->http_base && *cfg->http_base) ? cfg->http_base
                                                             : "https://matchmaker.krunker.io");
                char gl_host[256];
                url_extract_host(gl_url, gl_host, sizeof(gl_host));
                char *gl = NULL;
                size_t gl_len = 0;
                int gl_status = 0;
                if (http_get_dyn(gl_url, proxy, session_cookie_for_host(cfg, gl_host), &gl,
                                 &gl_len, &gl_status, 512u * 1024u) == 0 &&
                    gl_status == 200 && gl &&
                    kr_extract_version_from_gamelist(gl, g_client_meta.version_id,
                                                     sizeof(g_client_meta.version_id)) == 0) {
                    log_msg("client-meta: extracted live version_id=%s from game-list (%zuB)",
                            g_client_meta.version_id, gl_len);
                } else {
                    log_msg("client-meta: game-list version extraction failed (status=%d bytes=%zu)",
                            gl_status, gl_len);
                }
                free(gl);
            }

            if (!g_client_meta.version_id[0]) {
                snprintf(g_client_meta.version_id, sizeof(g_client_meta.version_id), "%s",
                         KR_FALLBACK_VERSION_ID);
                g_client_meta.used_fallback = 1;
                log_msg("client-meta: falling back to hardcoded version_id=%s",
                        g_client_meta.version_id);
            }
        }
    }

    if (!cfg->client_version_id[0]) {
        snprintf(cfg->client_version_id, sizeof(cfg->client_version_id), "%s",
                 g_client_meta.version_id);
    }
    if (!cfg->client_build[0]) {
        snprintf(cfg->client_build, sizeof(cfg->client_build), "%s", g_client_meta.client_build);
    }
    cfg->client_meta_fallback = g_client_meta.used_fallback;
    if (!cfg->data_query[0]) {
        snprintf(cfg->data_query, sizeof(cfg->data_query), "{\"v\":\"%.119s\"}",
                 cfg->client_version_id[0] ? cfg->client_version_id : g_client_meta.version_id);
    }
}

static int matchmaker_seek_game(KrConfig *cfg, KrLobbyMeta *out_lobby_meta) {
    for (int attempt = 0; attempt < 6; attempt++) {
        HttpExtraHeaders extra;
        memset(&extra, 0, sizeof(extra));
        add_session_cookie_header(cfg, cfg->http_base, 1, &extra);
        if (cfg->access_token[0]) {
            char line[4096];
            snprintf(line, sizeof(line), "Authorization: Bearer %s\r\n", cfg->access_token);
            http_extra_add(&extra, line);
        }

        char captcha_tok[4096];
        captcha_tok[0] = '\0';
        if (cfg->captcha_bridge[0]) {
            (void)kr_captcha_bridge_fetch(cfg, captcha_tok, sizeof(captcha_tok));
        } else if (cfg->captcha_token[0]) {
            snprintf(captcha_tok, sizeof(captcha_tok), "%s", cfg->captcha_token);
            /* Single-use token: consume so retries never replay a stale one. */
            cfg->captcha_token[0] = '\0';
        }

        char url[8192];
        int requested_target = (cfg->target_game_id[0] && !cfg->sticky_fallback) ? 1 : 0;
        (void)kr_build_seek_game_url(cfg->http_base, cfg->region,
                                     requested_target ? cfg->target_game_id : NULL,
                                     cfg->validation_token, cfg->data_query,
                                     captcha_tok, cfg->access_token, url, sizeof(url));
        log_msg("seek-game: attempt=%d region=%s target_game_id=%s validationToken=%zuB "
                "accessToken=%zuB dataQuery=%zuB captchaToken=%s (%zuB)",
                attempt + 1, cfg->region, requested_target ? cfg->target_game_id : "(any)",
                strlen(cfg->validation_token), strlen(cfg->access_token),
                strlen(cfg->data_query), captcha_tok[0] ? "present" : "absent",
                strlen(captcha_tok));

        HttpResp hr;
        memset(&hr, 0, sizeof(hr));
        if (http_get_ex(url, cfg->use_proxy ? cfg->proxy_url : NULL, &extra, &hr) != 0) {
            log_msg("seek-game: request failed (attempt %d)", attempt + 1);
        } else if (hr.status == 200 && kr_parse_seek_lobby_meta(hr.body, out_lobby_meta) == 0) {
            cfg->captcha_gated = 0;
            cfg->token_refresh_rate_limited = 0;
            cfg->last_seek_error_body[0] = '\0';
            if (seek_resp_is_custom(hr.body)) {
                log_msg("rejecting custom lobby from seek-game gameId=%s",
                        out_lobby_meta->game_id);
                cfg->target_game_id[0] = '\0';
                cfg->sticky_fallback = 1;
                snprintf(cfg->sticky_fallback_reason, sizeof(cfg->sticky_fallback_reason),
                         "rejected_custom_seek");
                sleep_ms(backoff_with_jitter_ms(1, 0, 2));
                (void)refresh_public_tokens(cfg);
                continue;
            }
            log_msg("seek-game HTTP 200 gameId=%s", out_lobby_meta->game_id);
            if (requested_target && strcmp(out_lobby_meta->game_id, cfg->target_game_id) != 0) {
                char creason[96];
                if (json_str(hr.body, "changeReason", creason, sizeof(creason)) != 0 ||
                    !creason[0]) {
                    snprintf(creason, sizeof(creason), "matchmaker_reassigned");
                }
                cfg->sticky_fallback = 1;
                snprintf(cfg->sticky_fallback_reason, sizeof(cfg->sticky_fallback_reason), "%s",
                         creason);
                log_msg("seek-game: sticky target %s reassigned to %s (reason=%s)",
                        cfg->target_game_id, out_lobby_meta->game_id, cfg->sticky_fallback_reason);
            }
            log_msg("matchmaker lobby host=%s port=%d wsPort=%d path=%s clientKey=%s",
                    out_lobby_meta->host, out_lobby_meta->port, out_lobby_meta->ws_port,
                    out_lobby_meta->path, out_lobby_meta->client_key);
            return 0;
        } else {
            char err[128];
            snprintf(cfg->last_seek_error_body, sizeof(cfg->last_seek_error_body), "%.*s",
                     (int)(sizeof(cfg->last_seek_error_body) - 1), hr.body);
            log_msg("seek-game: HTTP %d body=%s", hr.status, hr.body);
            if (hr.status == 429) {
                cfg->token_refresh_rate_limited = 1;
                log_msg("seek-game: HTTP 429 rate limited on egress %s region=%s",
                        cfg->selected_egress[0] ? cfg->selected_egress : "(unset)",
                        cfg->region[0] ? cfg->region : "us-nj");
                return -3;
            }
            if (json_str(hr.body, "error", err, sizeof(err)) == 0) {
                log_msg("seek-game: matchmaker error: %s", err);
                /* CaptchaRequired: treat as a first-class gate state. Do not
                 * hammer crucible/login or retry the same egress in a tight
                 * loop; return immediately so the caller records captcha_gated,
                 * backs off with jitter, and rotates egress/region. */
                if (strcmp(err, "CaptchaRequired") == 0) {
                    cfg->captcha_gated = 1;
                    cfg->captcha_gate_count++;
                    log_msg("seek-game: CaptchaRequired on egress %s region=%s (count=%d), "
                            "marking captcha_gated and rotating",
                            cfg->selected_egress[0] ? cfg->selected_egress : "(unset)",
                            cfg->region[0] ? cfg->region : "us-nj",
                            cfg->captcha_gate_count);
                    return -2;
                }
                /* If a sticky target gameId is gone or full, fall back to plain
                 * seek-game so the bot stays resilient and record the fallback. */
                if (requested_target && attempt >= 1) {
                    cfg->sticky_fallback = 1;
                    snprintf(cfg->sticky_fallback_reason, sizeof(cfg->sticky_fallback_reason),
                             "target_unavailable:%.96s", err);
                    log_msg("seek-game: sticky target %s unavailable (%s), falling back to "
                            "plain seek-game",
                            cfg->target_game_id, err);
                    if (refresh_public_tokens(cfg) == 429) return -3;
                    continue;
                }
            } else {
                log_msg("seek-game: HTTP %d with no gameId", hr.status);
                if (requested_target && attempt >= 1) {
                    cfg->sticky_fallback = 1;
                    snprintf(cfg->sticky_fallback_reason, sizeof(cfg->sticky_fallback_reason),
                             "target_http_%d", hr.status);
                    log_msg("seek-game: sticky target %s HTTP %d, falling back to plain seek-game",
                            cfg->target_game_id, hr.status);
                    if (refresh_public_tokens(cfg) == 429) return -3;
                    continue;
                }
            }
        }

        /* Transient: back off with jitter and take a fresh validation token. */
        int64_t wait_ms = backoff_with_jitter_ms(5, attempt, 30);
        log_msg("seek-game: retry %d in %lldms", attempt + 1, (long long)wait_ms);
        sleep_ms(wait_ms);

        char turl[600];
        snprintf(turl, sizeof(turl), "%s/generate-token", cfg->http_base);
        HttpExtraHeaders textra;
        memset(&textra, 0, sizeof(textra));
        add_session_cookie_header(cfg, turl, 1, &textra);
        HttpResp thr;
        memset(&thr, 0, sizeof(thr));
        if (http_get_ex(turl, cfg->use_proxy ? cfg->proxy_url : NULL,
                        textra.len ? &textra : NULL, &thr) == 0 &&
            thr.status == 200) {
            char vt[4096];
            snprintf(vt, sizeof(vt), "%s", thr.body);
            char *nl = strpbrk(vt, "\r\n");
            if (nl) *nl = '\0';
            snprintf(cfg->validation_token, sizeof(cfg->validation_token), "%s", vt);
        } else if (thr.status == 429) {
            cfg->token_refresh_rate_limited = 1;
            log_msg("seek-game: generate-token HTTP 429, stopping retries on this egress");
            return -3;
        }
    }
    return -1;
}

/* ------------------------------------------------------------------ */
/* WARP egress pool selection                                          */
/* ------------------------------------------------------------------ */

/* Extract a string field from a JSON object block: "key":"value". */
static int json_block_str(const char *block, const char *key, char *out, size_t cap) {
    char pat[64];
    snprintf(pat, sizeof(pat), "\"%s\"", key);
    const char *p = strstr(block, pat);
    if (!p) return -1;
    p += strlen(pat);
    while (*p == ' ' || *p == ':') p++;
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

/* Extract a boolean field from a JSON object block: "key":true / false. */
static int json_block_bool(const char *block, const char *key) {
    char pat[64];
    snprintf(pat, sizeof(pat), "\"%s\"", key);
    const char *p = strstr(block, pat);
    if (!p) return 0;
    p += strlen(pat);
    while (*p == ' ' || *p == ':') p++;
    return strncmp(p, "true", 4) == 0;
}

/* Pick one egress IP from the WARP pool, uniformly at random, and return
 * that IP's PRIMARY member url.
 *
 * The pool has several tunnels per egress IP. The matchmaker rate limits by
 * egress IP, so what matters for seat distribution is the IP, not the tunnel.
 * The rule is therefore: pick one of the distinct egress IPs uniformly at
 * random and use that IP's primary port (the member flagged
 * "primary_for_ip": true). If a member for the chosen IP has no primary flag
 * the first healthy member for that IP is used instead.
 *
 * exclude / exclude_count list egress IPs that already failed and must not
 * be picked again.
 *
 * Returns 0 on success, -1 when no usable IP is left. */
static int warp_pool_pick(const char *path, char *out_url, size_t url_cap, char *out_egress,
                          size_t egress_cap, char (*exclude)[64], size_t exclude_count) {
    FILE *fp = fopen(path, "r");
    if (!fp) return -1;

    /* Read the whole file, it is small and the member objects span lines. */
    char *buf = malloc(65536);
    if (!buf) {
        fclose(fp);
        return -1;
    }
    size_t n = fread(buf, 1, 65535, fp);
    buf[n] = '\0';
    fclose(fp);

    /* Find the members array. */
    const char *m = strstr(buf, "\"members\"");
    if (!m) {
        free(buf);
        return -1;
    }
    const char *arr = strchr(m, '[');
    if (!arr) {
        free(buf);
        return -1;
    }

    /* One entry per distinct egress IP. */
    char ip_url[64][256];
    char ip_addr[64][64];
    int ip_count = 0;

    /* Walk the member objects. */
    const char *p = arr;
    while ((p = strchr(p, '{')) != NULL) {
        const char *close = strchr(p, '}');
        if (!close) break;
        size_t blen = (size_t)(close - p);
        char block[4096];
        if (blen >= sizeof(block)) {
            p = close + 1;
            continue;
        }
        memcpy(block, p, blen);
        block[blen] = '\0';

        char url[256] = "";
        char eip[64] = "";
        if (json_block_str(block, "url", url, sizeof(url)) != 0) {
            p = close + 1;
            continue;
        }
        if (json_block_str(block, "egress_ip", eip, sizeof(eip)) != 0) eip[0] = '\0';
        int healthy = json_block_bool(block, "healthy");
        int primary = json_block_bool(block, "primary_for_ip");
        p = close + 1;

        if (!healthy) continue;

        /* Find this IP in the distinct list. */
        int idx = -1;
        for (int i = 0; i < ip_count; i++) {
            if (strcmp(ip_addr[i], eip) == 0) {
                idx = i;
                break;
            }
        }
        if (idx < 0) {
            if (ip_count >= 64) continue;
            idx = ip_count++;
            snprintf(ip_addr[idx], sizeof(ip_addr[0]), "%s", eip);
            snprintf(ip_url[idx], sizeof(ip_url[0]), "%s", url);
        } else if (primary) {
            /* A primary member replaces the fallback for this IP. */
            snprintf(ip_url[idx], sizeof(ip_url[0]), "%s", url);
        }
    }
    free(buf);

    if (ip_count <= 0) return -1;

    /* Uniform random pick over the distinct egress IPs, skipping the ones
     * that already failed. */
    int candidates[64];
    int ncand = 0;
    for (int i = 0; i < ip_count; i++) {
        int skip = 0;
        for (size_t e = 0; e < exclude_count; e++) {
            if (strcmp(exclude[e], ip_addr[i]) == 0) {
                skip = 1;
                break;
            }
        }
        if (!skip) candidates[ncand++] = i;
    }
    if (ncand <= 0) return -1;

    int idx = candidates[rand() % ncand];
    snprintf(out_url, url_cap, "%s", ip_url[idx]);
    snprintf(out_egress, egress_cap, "%s", ip_addr[idx]);
    return 0;
}

static int run_session(KrConfig *cfg) {
    char ws_url[8192], host[256], path[8192], game_id[128], peer_addr[320];
    KrLobbyMeta lobby_meta;
    memset(&lobby_meta, 0, sizeof(lobby_meta));
    int port = 0;
    int use_tls = 0;

    snprintf(ws_url, sizeof(ws_url), "%s", cfg->ws_url);
    const char *rest = ws_url;
    if (strncmp(rest, "ws://", 5) == 0) {
        rest += 5;
    } else if (strncmp(rest, "wss://", 6) == 0) {
        rest += 6;
        use_tls = 1;
    } else {
        log_msg("bad ws url: %s", ws_url);
        return 1;
    }
    const char *slash = strchr(rest, '/');
    const char *hostend = slash ? slash : rest + strlen(rest);
    {
        const char *colon = NULL;
        for (const char *p = rest; p < hostend; p++) {
            if (*p == ':') colon = p;
        }
        size_t n = colon ? (size_t)(colon - rest) : (size_t)(hostend - rest);
        if (n >= sizeof(host)) n = sizeof(host) - 1;
        memcpy(host, rest, n);
        host[n] = '\0';
        if (colon) port = atoi(colon + 1);
        if (!slash) snprintf(path, sizeof(path), "/");
        else snprintf(path, sizeof(path), "%s", slash);
    }
    if (port <= 0) port = use_tls ? 443 : 80;

    KrState st;
    memset(&st, 0, sizeof(st));
    generate_session_nonce(st.session_nonce);
    snprintf(st.title, sizeof(st.title), "%s", cfg->title);
    /* The player name travels in the C2S ["sb", "welc", name] packet, not in
     * the enter array. Keep it on the state so the ready handler can use it. */
    snprintf(st.player_name, sizeof(st.player_name), "%s", cfg->name);
    st.class_index = cfg->class_index;
    st.profile_id = cfg->profile_id;
    st.self_sid = -1;
    st.self_peer_idx = -1;
    st.ctrl_fd = -1;
    st.manual_move_dir = -1;
    st.ping_ms = -1.0;
    st.weapon_index = 9;
    st.weapon_index_locked = 0;
    st.t0 = now_monotonic();
    st.fps_window_start_mono = st.t0;
    st.t0_ms = now_wall_ms();
    st.trace = cfg->trace;
    st.no_heartbeat = cfg->no_heartbeat;
    snprintf(st.end_reason, sizeof(st.end_reason), "duration_reached");

    /* Resolve the game id via seek-game when not pinned. */
    game_id[0] = '\0';
    if (cfg->game_id && *cfg->game_id) {
        snprintf(game_id, sizeof(game_id), "%s", cfg->game_id);
    } else if (cfg->http_base && *cfg->http_base) {
        /* Public krunker.io matchmaker query. The tokens are required: without
         * validationToken + accessToken the matchmaker answers 400
         * {"error":"CaptchaRequired"} (proven live). */
        int seek_rc = matchmaker_seek_game(cfg, &lobby_meta);
        if (seek_rc == -2 || seek_rc == -3) {
            const char *reason = (seek_rc == -2) ? "captcha_gated" : "rate_limited";
            const char *serr = (seek_rc == -2) ? "CaptchaRequired" : "HTTP 429";
            snprintf(game_id, sizeof(game_id), "%s:default", cfg->region[0] ? cfg->region : "us-nj");
            snprintf(st.room_id, sizeof(st.room_id), "%s", game_id);
            snprintf(st.end_reason, sizeof(st.end_reason), "%s", reason);
            snprintf(st.server_error, sizeof(st.server_error), "%s", serr);
            cfg->last_span_ms = 0;
            snprintf(cfg->last_game_id, sizeof(cfg->last_game_id), "%s", game_id);
            snprintf(cfg->last_room_id, sizeof(cfg->last_room_id), "%s", st.room_id);
            snprintf(cfg->last_end_reason, sizeof(cfg->last_end_reason), "%s", st.end_reason);
            snprintf(cfg->last_server_error, sizeof(cfg->last_server_error), "%s", st.server_error);
            write_summary(cfg, &st, "", "", ws_url, game_id);
            write_match_header(cfg, &st, "", game_id);
            printf("end_reason=%s\n", st.end_reason);
            printf("server_error=%s\n", st.server_error);
            printf("captcha_gated=%d\n", cfg->captcha_gated);
            printf("token_refresh_rate_limited=%d\n", cfg->token_refresh_rate_limited);
            printf("seek_error_body=%s\n", cfg->last_seek_error_body);
            return 4;
        }
        if (seek_rc != 0) {
            snprintf(game_id, sizeof(game_id), "%s:default", cfg->region[0] ? cfg->region : "us-nj");
        } else {
            snprintf(game_id, sizeof(game_id), "%s", lobby_meta.game_id);
            if (!lobby_meta.client_key[0] && cfg->session_client_key[0]) {
                snprintf(lobby_meta.client_key, sizeof(lobby_meta.client_key), "%s",
                         cfg->session_client_key);
            }
            if (lobby_meta.host[0]) {
                kr_build_ws_url_from_lobby(&lobby_meta, cfg->access_token,
                                           cfg->matchmaker_port_override, ws_url, sizeof(ws_url),
                                           host, sizeof(host), &port, path, sizeof(path));
                use_tls = 1;
            }
        }
    } else {
        snprintf(game_id, sizeof(game_id), "us-nj:default");
    }
    log_msg("game_id=%s ws=%s", game_id, ws_url);

    /* Open the transport. */
    Transport t;
    memset(&t, 0, sizeof(t));
    log_msg("connecting target=%s:%d tls=%d proxy=%s", host, port, use_tls,
            (cfg->use_proxy && cfg->proxy_url && *cfg->proxy_url) ? cfg->proxy_url : "(direct)");
    if (cfg->use_proxy && cfg->proxy_url && *cfg->proxy_url) {
        t.fd = http_connect(cfg->proxy_url, host, port, peer_addr, sizeof(peer_addr));
        if (t.fd < 0) {
            snprintf(st.end_reason, sizeof(st.end_reason), "connect_error");
            snprintf(cfg->last_end_reason, sizeof(cfg->last_end_reason), "%s", st.end_reason);
            write_summary(cfg, &st, "", "", ws_url, game_id);
            write_match_header(cfg, &st, "", game_id);
            printf("end_reason=%s\n", st.end_reason);
            printf("captcha_gated=%d\n", cfg->captcha_gated);
            return 2;
        }
    } else {
        t.fd = tcp_connect(host, port, 10);
        if (t.fd < 0) {
            snprintf(st.end_reason, sizeof(st.end_reason), "connect_error");
            snprintf(cfg->last_end_reason, sizeof(cfg->last_end_reason), "%s", st.end_reason);
            write_summary(cfg, &st, "", "", ws_url, game_id);
            write_match_header(cfg, &st, "", game_id);
            printf("end_reason=%s\n", st.end_reason);
            printf("captcha_gated=%d\n", cfg->captcha_gated);
            return 2;
        }
        snprintf(peer_addr, sizeof(peer_addr), "%s:%d", host, port);
    }
    {
        struct sockaddr_storage ss;
        socklen_t sl = sizeof(ss);
        if (getpeername(t.fd, (struct sockaddr *)&ss, &sl) == 0) {
            char hbuf[64];
            if (ss.ss_family == AF_INET) {
                struct sockaddr_in *s4 = (struct sockaddr_in *)&ss;
                inet_ntop(AF_INET, &s4->sin_addr, hbuf, sizeof(hbuf));
                snprintf(peer_addr, sizeof(peer_addr), "%s:%d", hbuf, ntohs(s4->sin_port));
            } else if (ss.ss_family == AF_INET6) {
                struct sockaddr_in6 *s6 = (struct sockaddr_in6 *)&ss;
                inet_ntop(AF_INET6, &s6->sin6_addr, hbuf, sizeof(hbuf));
                snprintf(peer_addr, sizeof(peer_addr), "[%s]:%d", hbuf, ntohs(s6->sin6_port));
            }
        }
    }
    snprintf(st.local_addr, sizeof(st.local_addr), "%s", peer_addr);
    note_peer_addr(&st, peer_addr);

    if (use_tls) {
        if (start_tls(&t, host) != 0) {
            ssl_close(&t);
            close(t.fd);
            snprintf(st.end_reason, sizeof(st.end_reason), "tls_error");
            snprintf(cfg->last_end_reason, sizeof(cfg->last_end_reason), "%s", st.end_reason);
            write_summary(cfg, &st, "", peer_addr, ws_url, game_id);
            write_match_header(cfg, &st, "", game_id);
            printf("end_reason=%s\n", st.end_reason);
            printf("captcha_gated=%d\n", cfg->captcha_gated);
            return 2;
        }
    }

    /* WebSocket upgrade with the krunker handshake query.
     *
     * The public lobby needs gameId, clientKey and the matchmaker accessToken
     * as query parameters. In public mode the matchmaker already built that
     * exact path (see the seek-game block above) and we must use it verbatim.
     * In private / edge mode there is no matchmaker, so we synthesise the same
     * shape locally with our own session nonce. */
    char ws_path[8192];
    if (cfg->test_ws) {
        snprintf(ws_path, sizeof(ws_path), "%.*s", (int)(sizeof(ws_path) - 1),
                 cfg->test_ws_path);
    } else if (cfg->public_mode) {
        snprintf(ws_path, sizeof(ws_path), "%.*s", (int)(sizeof(ws_path) - 1), path);
    } else {
        char client_key[64];
        char genc[256], cenc[192], nenc[128];
        snprintf(client_key, sizeof(client_key), "kn-c11-%d", (int)getpid());
        url_encode(game_id, genc, sizeof(genc));
        url_encode(client_key, cenc, sizeof(cenc));
        url_encode(st.session_nonce, nenc, sizeof(nenc));
        const char *q = strchr(path, '?');
        char base[1024];
        if (q) {
            size_t n = (size_t)(q - path);
            if (n >= sizeof(base)) n = sizeof(base) - 1;
            memcpy(base, path, n);
            base[n] = '\0';
        } else {
            snprintf(base, sizeof(base), "%.*s", (int)(sizeof(base) - 1), path);
        }
        snprintf(ws_path, sizeof(ws_path), "%s?gameId=%s&clientKey=%s&at=%s&luau=2", base,
                 genc, cenc, nenc);
    }
    /* The krunker client always sends the site origin, NOT the lobby origin.
     * The public lobby rejects the handshake with HTTP 400 when Origin is
     * the lobby host (verified: the reference harness sends
     * "https://krunker.io" and gets 101 Switching Protocols). */
    char origin[320];
    if (cfg->public_mode)
        snprintf(origin, sizeof(origin), "https://krunker.io");
    else
        snprintf(origin, sizeof(origin), "http%s://%s", use_tls ? "s" : "", host);
    log_msg("WS handshake: host=%s origin=%s path_len=%zu", host, origin, strlen(ws_path));
    if (ws_handshake(&t, host, ws_path, origin, session_cookie_for_host(cfg, host)) != 0) {
        ssl_close(&t);
        close(t.fd);
        snprintf(st.end_reason, sizeof(st.end_reason), "ws_handshake_error");
        snprintf(cfg->last_end_reason, sizeof(cfg->last_end_reason), "%s", st.end_reason);
        write_summary(cfg, &st, "", peer_addr, ws_url, game_id);
        write_match_header(cfg, &st, "", game_id);
        printf("end_reason=%s\n", st.end_reason);
        printf("captcha_gated=%d\n", cfg->captcha_gated);
        return 2;
    }
    log_msg("WS handshake ok, peer=%s", peer_addr);

    /* Open the shard. */
    char shard_path[1200];
    long long ts = (long long)time(NULL);
    long pid_tag = (long)getpid();
    if (cfg->out_dir && *cfg->out_dir) {
        if (cfg->sticky_mode) {
            snprintf(shard_path, sizeof(shard_path), "%s/krunker_c11_%s_%lld_p%ld_s%02d.jsonl",
                     cfg->out_dir, cfg->title, ts, pid_tag,
                     cfg->session_index > 0 ? cfg->session_index : 1);
        } else {
            snprintf(shard_path, sizeof(shard_path), "%s/krunker_c11_%s_%lld_p%ld.jsonl",
                     cfg->out_dir, cfg->title, ts, pid_tag);
        }
    } else {
        if (cfg->sticky_mode) {
            snprintf(shard_path, sizeof(shard_path), "krunker_c11_%s_%lld_p%ld_s%02d.jsonl",
                     cfg->title, ts, pid_tag, cfg->session_index > 0 ? cfg->session_index : 1);
        } else {
            snprintf(shard_path, sizeof(shard_path), "krunker_c11_%s_%lld_p%ld.jsonl",
                     cfg->title, ts, pid_tag);
        }
    }
    {
        time_t now = time(NULL);
        struct tm g;
        gmtime_r(&now, &g);
        strftime(st.started_utc, sizeof(st.started_utc), "%Y-%m-%dT%H:%M:%SZ", &g);
        snprintf(st.ended_utc, sizeof(st.ended_utc), "%s", st.started_utc);
    }
    snprintf(st.match_id, sizeof(st.match_id), "%s_%lld", game_id, ts);
    snprintf(st.round_id, sizeof(st.round_id), "round-1");
    snprintf(st.room_id, sizeof(st.room_id), "%s", game_id);
    st.map_index = -1;
    snprintf(st.map_name, sizeof(st.map_name), "%s", "unknown");
    char meta_prefix[2048];
    snprintf(meta_prefix, sizeof(meta_prefix),
             "{\"ev\":\"meta\",\"schema_version\":%d,\"schema\":\"c11_krunker_v3\",\"title\":\"%s\","
             "\"profile_id\":%d,\"match_id\":\"%s\",\"round_id\":\"%s\",\"room_id\":\"%s\","
             "\"game_id\":\"%.64s\",\"region\":\"%.32s\",\"map_index\":%d,\"ws_url\":\"%.512s\","
             "\"peer_addr\":\"%.128s\",\"session_nonce\":\"%s\",\"t0_ms\":%lld",
             SHARD_SCHEMA_VERSION, cfg->title, cfg->profile_id, st.match_id, st.round_id,
             st.room_id, game_id, cfg->region[0] ? cfg->region : "unknown", st.map_index, ws_url,
             peer_addr, st.session_nonce, (long long)st.t0_ms);
    if (shard_open(&st, shard_path, meta_prefix) != 0) {
        log_msg("cannot open shard %s", shard_path);
        ssl_close(&t);
        close(t.fd);
        return 1;
    }

    /* Main loop. */
    st.live_fd = -1;
    {
        const char *base = strrchr(shard_path, '/');
        base = base ? (base + 1) : shard_path;
        snprintf(st.shard_match_id, sizeof(st.shard_match_id), "live_%.120s", base);
        size_t ml = strlen(st.shard_match_id);
        if (ml > 6 && strcmp(st.shard_match_id + ml - 6, ".jsonl") == 0) {
            st.shard_match_id[ml - 6] = '\0';
        }
        const char *lpath = getenv("KR_LIVE_FEED_SOCK");
        if (!lpath || !lpath[0]) lpath = "/var/lib/krunkbots/ctrl/live_feed.sock";
        int lfd = socket(AF_UNIX, SOCK_DGRAM, 0);
        if (lfd >= 0) {
            set_nonblock(lfd, 1);
            int fdflags = fcntl(lfd, F_GETFD, 0);
            if (fdflags >= 0) fcntl(lfd, F_SETFD, fdflags | FD_CLOEXEC);
            memset(&st.live_addr, 0, sizeof(st.live_addr));
            st.live_addr.sun_family = AF_UNIX;
            snprintf(st.live_addr.sun_path, sizeof(st.live_addr.sun_path), "%s", lpath);
            st.live_fd = lfd;
        }
    }
    ctrl_sock_open(&st);
    uint8_t *frame = (uint8_t *)malloc(WS_MAX_FRAME);
    if (!frame) {
        ctrl_sock_close(&st);
        shard_close(&st);
        ssl_close(&t);
        close(t.fd);
        return 1;
    }
    double deadline = st.t0 + (cfg->duration_s > 0 ? cfg->duration_s : 30.0);
    uint32_t seq = 1;
    double next_input = st.t0 + INPUT_INTERVAL_S;
    double next_ws_ping = st.t0 + 1.5;
    double next_telemetry_log = st.t0 + 5.0;
    double last_s2c_mono = st.t0;
    int was_entered = 0;
    int64_t last_state_ms = 0;

    while (now_monotonic() < deadline) {
        ctrl_drain(&st, &t);
        double now = now_monotonic();
        if (st.entered_game && !was_entered) {
            was_entered = 1;
            next_input = now;
        }
        if (now - last_s2c_mono >= 25.0) {
            log_msg("s2c stall watchdog: no frames for %.1fs, closing dead connection",
                    now - last_s2c_mono);
            snprintf(st.end_reason, sizeof(st.end_reason), "s2c_stall_timeout");
            break;
        }
        /* Periodic RFC 6455 WebSocket PING (0x09) to measure true socket/WS RTT
         * via CLOCK_MONOTONIC independently of game-layer sync cadence. */
        if (now >= next_ws_ping) {
            next_ws_ping = now + 2.0;
            st.ws_ping_token++;
            uint8_t tok[4] = {
                (uint8_t)(st.ws_ping_token >> 24),
                (uint8_t)(st.ws_ping_token >> 16),
                (uint8_t)(st.ws_ping_token >> 8),
                (uint8_t)(st.ws_ping_token & 0xff),
            };
            size_t ps = st.ws_ping_token & (WS_PING_RING_SZ - 1);
            st.ws_ping_tokens[ps] = st.ws_ping_token;
            st.ws_ping_sent_monos[ps] = now_monotonic();
            ws_send_control(&t, 0x09, tok, sizeof(tok));
        }
        if (now >= next_telemetry_log) {
            next_telemetry_log = now + 5.0;
            double out_ping = (st.ping_ms >= 0.0)
                                  ? st.ping_ms
                                  : ((st.server_ping_ms > 0) ? (double)st.server_ping_ms : -1.0);
            log_msg("telemetry ping_ms=%.1f fps=%.1f rtt_samples=%d s2c=%llu c2s=%llu",
                    out_ping, st.fps, st.rtt_sample_count,
                    (unsigned long long)st.s2c_total, (unsigned long long)st.c2s_total);
        }
        /* Spawn watchdog: prevent bots from sitting stuck in menu (joining,
         * ticks=0) when "ready" is delayed or "en" is rejected with "fe". */
        if (st.init_seen && !st.entered_game && !st.reject_custom) {
            if (st.enter_sent_mono == 0.0 && now - st.init_seen_mono >= 1.5 &&
                st.enter_attempts == 0) {
                log_msg("spawn watchdog: sending fallback ENTER_GAME (class=%d name=%s)",
                        st.class_index, st.player_name);
                c2s_send_enter(&st, &t, st.class_index, st.player_name);
                st.enter_sent_mono = now;
                st.enter_attempts++;
            } else if (now - st.init_seen_mono >= 45.0) {
                log_msg("spawn watchdog: timed out waiting to enter after %.1fs (attempts=%d "
                        "fe=%llu), reconnecting",
                        now - st.init_seen_mono, st.enter_attempts,
                        (unsigned long long)st.enter_rejected);
                snprintf(st.end_reason, sizeof(st.end_reason), "spawn_timeout");
                ws_send_control(&t, 0x08, NULL, 0);
                break;
            } else if (st.enter_sent_mono > 0.0) {
                double retry_gap = (st.enter_attempts < 8) ? 3.0 : 5.0;
                if (now - st.enter_sent_mono >= retry_gap) {
                    log_msg("spawn watchdog: retrying ENTER_GAME attempt=%d (fe=%llu)",
                            st.enter_attempts + 1, (unsigned long long)st.enter_rejected);
                    c2s_send_enter(&st, &t, st.class_index, st.player_name);
                    st.enter_sent_mono = now;
                    st.enter_attempts++;
                }
            }
        }
        /* Auto-respawn after death or round end: re-send ENTER_GAME once
         * GAME_DEATH_DELAY has elapsed, retrying every 2.5s until alive. */
        if (!st.self_dead && st.entered_game) {
            Peer *cur_self = self_peer(&st);
            if (cur_self && cur_self->seen && cur_self->hp <= 0) {
                st.self_dead = 1;
                st.respawn_at = now + 1.8;
                log_msg("dead watchdog: self hp=0 detected, scheduling respawn in 1.8s");
            }
        }
        if (st.self_dead && st.entered_game && now >= st.respawn_at) {
            log_msg("sending respawn ENTER_GAME (class=%d name=%s)", st.class_index,
                    st.player_name);
            c2s_send_enter(&st, &t, st.class_index, st.player_name);
            st.respawn_at = now + 1.5;
        }
        /* Send the input window at 60 Hz, the cadence the shipped client
         * uses (IDA 0x7bfb60 line 1026, > 16.0 ms per pump). */
        if (now >= next_input && st.entered_game && !cfg->no_input) {
            next_input += INPUT_INTERVAL_S;
            if (next_input < now - INPUT_INTERVAL_S) next_input = now;
            Peer *self = self_peer(&st);
            double yaw_milli = 0.0, pitch_milli = 0.0;
            if (self) {
                yaw_milli = self->yaw * 1000.0;
                pitch_milli = self->pitch * 1000.0;
            }
            /* Policy seam: c/kn_policy.c drives the bot. It returns 0 when a
             * decision was produced and -1 when the policy is not ready.
             * Without it we fall back to the last known aim and no input. */
            int move_dir = -1, shoot = 0, reload = 0, ads = 0, jump = 0, crouch = 0;
            ctrl_check_watchdog(&st, now);
            if (st.manual_control == 1) {
                if (!st.manual_yaw_init) ctrl_seed_angles(&st);
                yaw_milli = st.manual_yaw * 1000.0;
                pitch_milli = st.manual_pitch * 1000.0;
                move_dir = st.manual_move_dir;
                jump = st.manual_jump;
                crouch = st.manual_crouch;
                shoot = st.manual_shoot;
                ads = st.manual_ads;
                reload = st.manual_reload;
                if (self) {
                    self->yaw = st.manual_yaw;
                    self->pitch = st.manual_pitch;
                    double target_crouch = crouch ? 1.0 : 0.0;
                    double cstep = 0.0075 * INPUT_DT_MS;
                    if (self->crouch < target_crouch) {
                        self->crouch += cstep;
                        if (self->crouch > target_crouch) self->crouch = target_crouch;
                    } else if (self->crouch > target_crouch) {
                        self->crouch -= cstep;
                        if (self->crouch < target_crouch) self->crouch = target_crouch;
                    }
                    if (self->crouch < 0.0) self->crouch = 0.0;
                    if (self->crouch > 1.0) self->crouch = 1.0;
                }
            } else if (kn_policy_input(INPUT_DT_MS, &pitch_milli, &yaw_milli, &move_dir, &shoot,
                                       &reload) == 0) {
                st.policy_driven++;
                ads = kn_policy_last_ads();
                jump = kn_policy_last_jump();
                crouch = kn_policy_last_crouch();
                /* Macro tactical spine telemetry (zero-wallhack squad state). */
                {
                    int sq_role = kn_policy_last_role();
                    int sq_beh = kn_policy_last_behaviour();
                    int32_t sq_focus = kn_policy_last_focus_sid();
                    static int s_last_sq_beh = -1;
                    static int32_t s_last_sq_focus = -1;
                    if ((sq_beh != 0 && sq_beh != s_last_sq_beh) ||
                        (sq_focus >= 0 && sq_focus != s_last_sq_focus)) {
                        log_msg("tactical spine: role=%d beh=%d focus_sid=%d move_dir=%d shoot=%d",
                                sq_role, sq_beh, (int)sq_focus, move_dir, shoot);
                    }
                    s_last_sq_beh = sq_beh;
                    s_last_sq_focus = sq_focus;
                }
                if (self) {
                    double syaw = yaw_milli / 1000.0;
                    while (syaw > 3.14159265358979323846) syaw -= 6.28318530717958647692;
                    while (syaw < -3.14159265358979323846) syaw += 6.28318530717958647692;
                    self->yaw = syaw;
                    self->pitch = pitch_milli / 1000.0;
                    double target_crouch = crouch ? 1.0 : 0.0;
                    double cstep = 0.0075 * INPUT_DT_MS;
                    if (self->crouch < target_crouch) {
                        self->crouch += cstep;
                        if (self->crouch > target_crouch) self->crouch = target_crouch;
                    } else if (self->crouch > target_crouch) {
                        self->crouch -= cstep;
                        if (self->crouch < target_crouch) self->crouch = target_crouch;
                    }
                    if (self->crouch < 0.0) self->crouch = 0.0;
                    if (self->crouch > 1.0) self->crouch = 1.0;
                }
            } else {
                move_dir = -1;
                shoot = 0;
                reload = 0;
            }
            /* Anti-inactivity keepalive: during slow transitions, stalled
             * spawn/respawn states, or policy-unavailable windows, emit a
             * valid move_dir/yaw/shoot delta every 8s so Krunker does not
             * kick the session for inactivity. */
            if (st.manual_control != 1) {
                int has_activity = (move_dir >= 0 || shoot || jump || reload || crouch ||
                                    fabs(yaw_milli - st.last_sent_yaw_milli) >= 5.0 ||
                                    fabs(pitch_milli - st.last_sent_pitch_milli) >= 5.0);
                if (has_activity) {
                    st.last_active_input_mono = now;
                } else if (st.last_active_input_mono <= 0.0) {
                    st.last_active_input_mono = now;
                } else if (now - st.last_active_input_mono >= 8.0) {
                    int p = st.keepalive_pulse++;
                    move_dir = (p & 1) ? 0 : 4;
                    yaw_milli += (p & 1) ? 25.0 : -25.0;
                    if (!st.self_dead && (p % 3) == 0) shoot = 1;
                    st.last_active_input_mono = now;
                    log_msg("anti-inactivity keepalive pulse=%d move_dir=%d shoot=%d dead=%d",
                            p + 1, move_dir, shoot, st.self_dead);
                }
            }
            st.last_sent_yaw_milli = yaw_milli;
            st.last_sent_pitch_milli = pitch_milli;
            /* Physics-clamped 60Hz client prediction bridging up to 1000ms between
             * authoritative server "l" packets (Krunker sends "l" ~every 700-900ms
             * at high ping). Applies move_dir accel, jump, gravity, and map AABBs. */
            if (!st.self_dead && self && self->seen && st.last_self_pos_t_ms > 0) {
                int64_t now_ms = now_wall_ms();
                if (now_ms - st.last_self_pos_t_ms <= 1000) {
                    double dt_s = INPUT_DT_MS / 1000.0;
                    kn_policy_step_client_pred(&self->x, &self->y, &self->z, &self->vx,
                                               &self->vy, &self->vz, &self->on_ground,
                                               self->yaw, move_dir, jump, crouch, dt_s);
                    policy_feed_peer(&st, self);
                }
            }
            st.last_move_dir = move_dir;
            st.last_shoot = shoot;
            st.last_ads = ads;
            st.last_jump = jump;
            st.last_reload = reload;
            st.last_crouch = crouch;
            {
                uint32_t send_seq = seq++;
                st.input_sent_seq[send_seq & (RTT_RING_SZ - 1)] = send_seq;
                st.input_sent_mono[send_seq & (RTT_RING_SZ - 1)] = now_monotonic();
                {
                    InputHist *ih = &st.input_hist[send_seq & 63];
                    ih->seq = send_seq;
                    ih->yaw = self ? self->yaw : (yaw_milli / 1000.0);
                    ih->pitch = self ? self->pitch : (pitch_milli / 1000.0);
                    ih->dt_ms = INPUT_DT_MS;
                    ih->move_dir = move_dir;
                    ih->jump = jump;
                    ih->crouch = crouch;
                    st.last_sent_seq = send_seq;
                }
                int swap_weap = (self && self->ammo_seen && self->ammo == 0 && shoot && !reload &&
                                 (send_seq & 31u) == 0)
                                    ? 1
                                    : 0;
                if (c2s_send_input(&st, &t, send_seq, INPUT_DT_MS, pitch_milli, yaw_milli, move_dir,
                                   shoot, ads, jump, reload, crouch, swap_weap) < 0) {
                    log_msg("transport write error on c2s_send_input, closing connection");
                    snprintf(st.end_reason, sizeof(st.end_reason), "write_error");
                    break;
                }
            }
            /* Emit a state record for the self player every input tick. */
            if (self && self->seen) {
                st.input_seq++;
                st.fps_window_ticks++;
                double fps_now = now_monotonic();
                double fps_elapsed = fps_now - st.fps_window_start_mono;
                if (fps_elapsed >= 1.0) {
                    st.fps = (double)st.fps_window_ticks / fps_elapsed;
                    st.fps_window_start_mono = fps_now;
                    st.fps_window_ticks = 0;
                } else if (st.fps <= 0.0 && fps_elapsed >= 0.25 && st.fps_window_ticks >= 5) {
                    st.fps = (double)st.fps_window_ticks / fps_elapsed;
                }
                int64_t t_ms = now_wall_ms();
                double cdt = INPUT_DT_MS;
                if (last_state_ms > 0) {
                    double d = (double)(t_ms - last_state_ms);
                    if (isfinite(d) && d > 0.0 && d < 5000.0) cdt = d;
                }
                last_state_ms = t_ms;
                /* Time-based decay of visual reconciliation offset toward authoritative server pos. */
                double decay = pow(0.78, (cdt > 0.0 ? cdt : INPUT_DT_MS) / INPUT_DT_MS);
                st.pred_corr_x *= decay;
                st.pred_corr_y *= decay;
                st.pred_corr_z *= decay;
                if (fabs(st.pred_corr_x) < 0.05) st.pred_corr_x = 0.0;
                if (fabs(st.pred_corr_y) < 0.05) st.pred_corr_y = 0.0;
                if (fabs(st.pred_corr_z) < 0.05) st.pred_corr_z = 0.0;
                {
                    double auth_x = self->x, auth_y = self->y, auth_z = self->z;
                    self->x = auth_x + st.pred_corr_x;
                    self->y = auth_y + st.pred_corr_y;
                    self->z = auth_z + st.pred_corr_z;
                    emit_state_record(&st, self, t_ms, cdt, "krunker_ws_self", "wire_l");
                    self->x = auth_x;
                    self->y = auth_y;
                    self->z = auth_z;
                }
            }
        }
        /* Poll for an incoming frame, bounded by the next input deadline so
         * 60 Hz ticks are not starved by a 200 ms poll timeout. */
        int poll_ms = 50;
        if (st.entered_game) {
            double rem_ms = (next_input - now_monotonic()) * 1000.0;
            if (rem_ms < 1.0)
                poll_ms = 1;
            else if (rem_ms > 16.0)
                poll_ms = 16;
            else
                poll_ms = (int)rem_ms;
        }
        size_t flen = 0;
        uint8_t opcode = 0;
        int r = -2;
        int ws_ready = (t.ssl && SSL_pending(t.ssl) > 0) ? 1 : 0;
        if (!ws_ready && st.ctrl_fd >= 0) {
            struct pollfd pfds[2];
            pfds[0].fd = t.fd;
            pfds[0].events = POLLIN;
            pfds[0].revents = 0;
            pfds[1].fd = st.ctrl_fd;
            pfds[1].events = POLLIN;
            pfds[1].revents = 0;
            int pr = poll(pfds, 2, poll_ms);
            if (pr > 0) {
                if (pfds[1].revents & POLLIN) ctrl_drain(&st, &t);
                if (pfds[0].revents & (POLLIN | POLLERR | POLLHUP)) ws_ready = 1;
            } else if (pr < 0 && errno != EINTR) {
                r = -1;
            }
        } else {
            ws_ready = 1;
        }
        if (ws_ready && r != -1) {
            r = ws_read_frame(&t, frame, WS_MAX_FRAME, &flen, &opcode,
                              (st.ctrl_fd >= 0) ? 0 : poll_ms);
        }
        if (r == 1) {
            last_s2c_mono = now_monotonic();
            if (opcode == 0x02 || opcode == 0x01) {
                handle_s2c(&st, &t, frame, flen);
                if (st.reject_custom) {
                    log_msg("disconnecting rejected custom lobby gameId=%s map=%d",
                            game_id[0] ? game_id : "unknown", st.map_index);
                    cfg->target_game_id[0] = '\0';
                    snprintf(st.end_reason, sizeof(st.end_reason), "rejected_custom_lobby");
                    ws_send_control(&t, 0x08, NULL, 0);
                    break;
                }
                if (st.self_sid >= 0) st.self_sid_known = 1;
            } else if (opcode == 0x08) {
                log_msg("server sent close frame");
                snprintf(st.end_reason, sizeof(st.end_reason), "%s",
                         st.server_error_seen ? "server_error" : "server_close_frame");
                break;
            } else if (opcode == 0x09) {
                /* Reply to server RFC 6455 Ping with a properly masked Pong (0x0A). */
                size_t plen = flen < 125 ? flen : 125;
                ws_send_control(&t, 0x0A, frame, plen);
            } else if (opcode == 0x0A) {
                /* RFC 6455 Pong reply to our periodic WS Ping probe. */
                if (flen == 4) {
                    uint32_t tok = ((uint32_t)frame[0] << 24) | ((uint32_t)frame[1] << 16) |
                                   ((uint32_t)frame[2] << 8) | (uint32_t)frame[3];
                    for (size_t i = 0; i < WS_PING_RING_SZ; i++) {
                        if (st.ws_ping_sent_monos[i] > 0.0 && st.ws_ping_tokens[i] == tok) {
                            double rtt_ms = (now_monotonic() - st.ws_ping_sent_monos[i]) * 1000.0;
                            st.ws_ping_sent_monos[i] = 0.0;
                            record_rtt_sample(&st, rtt_ms);
                            break;
                        }
                    }
                }
            }
        } else if (r == 0) {
            log_msg("connection closed by peer");
            snprintf(st.end_reason, sizeof(st.end_reason), "%s",
                     st.server_error_seen ? "server_error" : "peer_closed");
            break;
        } else if (r == -1) {
            log_msg("transport error");
            snprintf(st.end_reason, sizeof(st.end_reason), "%s",
                     st.server_error_seen ? "server_error" : "transport_error");
            break;
        }
        if (st.shard.limit_hit) {
            snprintf(st.end_reason, sizeof(st.end_reason), "shard_total_limit_reached");
            break;
        }
    }
    if (cfg->sticky_mode && cfg->sticky_session_cap_s > 0.0 &&
        strcmp(st.end_reason, "duration_reached") == 0) {
        snprintf(st.end_reason, sizeof(st.end_reason), "session_cap_rejoin");
    }
    log_msg("session loop ended (end_reason=%s)", st.end_reason);

    /* Emit one final state record per known peer so the shard has a full peer set. */
    for (int i = 0; i < st.peer_count; i++) {
        Peer *p = &st.peers[i];
        if (!p->seen) continue;
        st.input_seq++;
        emit_state_record(&st, p, now_wall_ms(), 50.0, "krunker_ws_peer", "wire_k");
    }

    shard_close(&st);
    if (st.live_fd >= 0) {
        close(st.live_fd);
        st.live_fd = -1;
    }
    ctrl_sock_close(&st);
    free(frame);
    ssl_close(&t);
    close(t.fd);
    mp_buf_free(&st.c2s_buf);
    mp_tree_free(&st.s2c_tree);

    {
        time_t now = time(NULL);
        struct tm g;
        gmtime_r(&now, &g);
        strftime(st.ended_utc, sizeof(st.ended_utc), "%Y-%m-%dT%H:%M:%SZ", &g);
    }
    st.span_ms = (st.last_t_ms > st.first_t_ms) ? (st.last_t_ms - st.first_t_ms) : 0;
    if (st.span_ms == 0 && st.s2c_total > 0) {
        long long wall_span = (long long)((now_monotonic() - st.t0) * 1000.0);
        if (wall_span > 0) st.span_ms = wall_span;
    }
    cfg->last_span_ms = st.span_ms;
    snprintf(cfg->last_game_id, sizeof(cfg->last_game_id), "%s", game_id);
    snprintf(cfg->last_room_id, sizeof(cfg->last_room_id), "%s", st.room_id);
    snprintf(cfg->last_end_reason, sizeof(cfg->last_end_reason), "%s", st.end_reason);
    snprintf(cfg->last_server_error, sizeof(cfg->last_server_error), "%s", st.server_error);
    cfg->last_self_sid = st.self_sid;
    cfg->last_peer_count = st.peer_count;
    cfg->last_shard_records = st.shard.records;

    write_summary(cfg, &st, shard_path, peer_addr, ws_url, game_id);
    write_match_header(cfg, &st, shard_path, game_id);

    printf("shard_path=%s\n", shard_path);
    printf("shard_bytes=%zu\n", st.shard.total_bytes);
    printf("shard_segments=%u\n", st.shard.segments_opened);
    printf("shard_records=%llu\n", (unsigned long long)st.shard.records);
    printf("first_t_ms=%lld\n", (long long)st.first_t_ms);
    printf("last_t_ms=%lld\n", (long long)st.last_t_ms);
    printf("peer_addr=%s\n", peer_addr);
    printf("game_id=%s\n", game_id);
    printf("target_game_id=%s\n", cfg->target_game_id[0] ? cfg->target_game_id : game_id);
    printf("room=%s\n", st.room_id);
    printf("session_index=%d\n", cfg->session_index > 0 ? cfg->session_index : 1);
    printf("room_occupancy_ms=%lld\n", (long long)(cfg->room_occupancy_ms + st.span_ms));
    printf("self_sid=%d\n", st.self_sid);
    printf("peer_count=%d\n", st.peer_count);
    printf("s2c_frames=%llu\n", (unsigned long long)st.s2c_total);
    printf("c2s_frames=%llu\n", (unsigned long long)st.c2s_total);
    printf("decode_errors=%llu\n", (unsigned long long)st.decode_errors);
    printf("span_ms=%lld\n", (long long)st.span_ms);
    {
        double rmin, rmed, rp95, rmax;
        compute_rtt_stats(&st, &rmin, &rmed, &rp95, &rmax);
        double out_ping = (st.ping_ms >= 0.0)
                              ? st.ping_ms
                              : ((st.server_ping_ms > 0) ? (double)st.server_ping_ms : -1.0);
        printf("ping_ms=%.1f\n", out_ping);
        printf("ping_min_ms=%.1f\n", rmin);
        printf("ping_median_ms=%.1f\n", rmed);
        printf("ping_p95_ms=%.1f\n", rp95);
        printf("ping_max_ms=%.1f\n", rmax);
        printf("ping_samples=%d\n", st.rtt_sample_count);
        printf("server_ping_ms=%lld\n", (long long)st.server_ping_ms);
        printf("fps=%.1f\n", st.fps);
    }
    printf("end_reason=%s\n", st.end_reason);
    printf("server_error=%s\n", st.server_error);
    printf("sticky_fallback=%d\n", cfg->sticky_fallback);
    printf("captcha_gated=%d\n", cfg->captcha_gated);
    printf("token_refresh_rate_limited=%d\n", cfg->token_refresh_rate_limited);
    printf("seek_error_body=%s\n", cfg->last_seek_error_body);

    /* Did the server cut us short?
     *
     * The public lobby sends an "error" frame ("Socket error" or
     * "CONNECTION LIMITED") and then closes the socket, usually after a
     * fraction of a second. That is a FAILED session, not a successful one,
     * so it must return non-zero, otherwise the pool never rotates and the
     * bot sits on a dead lobby.
     *
     * A session that ran for a useful fraction of the requested duration is
     * counted as a success even if the server eventually cut it. */
    if (st.reject_custom) {
        log_msg("session rejected custom lobby gameId=%s map=%d; will re-seek official match",
                game_id[0] ? game_id : "unknown", st.map_index);
        return 3;
    }
    if (strcmp(st.end_reason, "s2c_stall_timeout") == 0 ||
        strcmp(st.end_reason, "spawn_timeout") == 0 ||
        strcmp(st.end_reason, "transport_error") == 0 ||
        strcmp(st.end_reason, "write_error") == 0) {
        log_msg("session failed with end_reason=%s span=%lldms",
                st.end_reason, (long long)st.span_ms);
        return 2;
    }
    if ((st.server_error_seen ||
         strcmp(st.end_reason, "peer_closed") == 0 ||
         strcmp(st.end_reason, "server_close_frame") == 0) &&
        st.span_ms < (int64_t)(cfg->duration_s * 1000.0 * 0.5)) {
        log_msg("session cut short (%s): span=%lldms error='%s'",
                st.end_reason, (long long)st.span_ms, st.server_error);
        return 2;
    }
    return 0;
}

/* ------------------------------------------------------------------ */
/* Self test: MessagePack + WebSocket + a mock krunker server           */
/* ------------------------------------------------------------------ */

static int mp_roundtrip_test(void) {
    MpBuf b;
    mp_buf_init(&b, 64);
    MpValue v;
    memset(&v, 0, sizeof(v));
    v.kind = MP_STR;
    v.v.s.p = "io-init";
    v.v.s.len = 7;
    mp_encode_value(&b, &v);
    MpRd r;
    r.data = b.buf;
    r.len = b.len;
    r.pos = 0;
    MpTree tree;
    memset(&tree, 0, sizeof(tree));
    size_t root = mp_tree_read(&tree, &r, 0);
    int ok = (!tree.err && tree.nodes[root].kind == MPV_STR && tree.nodes[root].v.s.len == 7 &&
              memcmp(tree.nodes[root].v.s.p, "io-init", 7) == 0);
    mp_tree_free(&tree);
    mp_buf_free(&b);
    if (!ok) {
        fprintf(stderr, "selftest: mp roundtrip FAILED\n");
        return -1;
    }
    /* Numeric round trips. */
    struct {
        MpKind k;
        double d;
    } cases[] = {{MP_UINT, 42}, {MP_INT, -7}, {MP_F64, 3.5}};
    for (size_t i = 0; i < sizeof(cases) / sizeof(cases[0]); i++) {
        MpBuf b2;
        mp_buf_init(&b2, 32);
        MpValue v2;
        memset(&v2, 0, sizeof(v2));
        v2.kind = cases[i].k;
        if (cases[i].k == MP_UINT)
            v2.v.u = (uint64_t)cases[i].d;
        else if (cases[i].k == MP_INT)
            v2.v.i = (int64_t)cases[i].d;
        else
            v2.v.f = cases[i].d;
        mp_encode_value(&b2, &v2);
        MpRd r2;
        r2.data = b2.buf;
        r2.len = b2.len;
        r2.pos = 0;
        MpTree t2;
        memset(&t2, 0, sizeof(t2));
        size_t root2 = mp_tree_read(&t2, &r2, 0);
        int bad = t2.err || mp_num(&t2.nodes[root2], -999) != cases[i].d;
        mp_tree_free(&t2);
        if (bad) {
            fprintf(stderr, "selftest: mp numeric case %zu FAILED\n", i);
            mp_buf_free(&b2);
            return -1;
        }
        mp_buf_free(&b2);
    }
    return 0;
}

static int ahnum_test(void) {
    KrState st;
    memset(&st, 0, sizeof(st));
    uint8_t t1[2], t2[2];
    ah_next(&st, "load", t1);
    ah_next(&st, "en", t2);
    if (!(t1[0] == 0 && t1[1] == 2)) {
        fprintf(stderr, "selftest: ahNum first trailer = {%u,%u}, want {0,2}\n", t1[0], t1[1]);
        return -1;
    }
    if (!(t2[0] == 0 && t2[1] == 4)) {
        fprintf(stderr, "selftest: ahNum second trailer = {%u,%u}, want {0,4}\n", t2[0], t2[1]);
        return -1;
    }
    return 0;
}

/* Captured krunker.io "init" frame from the master-owned kr-server
 * (KrunkRust kr-server, edge 172.16.5.10). Raw bytes, minus the 2-byte S2C
 * trailer (00 00). Ground truth parsed independently with a Python
 * MessagePack reader:
 *   element  0 = "init"
 *   element  1 = uint 0            (map_index)
 *   element  5 = array 0           (teamScores)
 *   element  7 = map 0             (lobby config)
 *   element 11 = str ""            (map_hash)
 *   element 12 = map {gor:1}       (syncData)
 *   element 13 = map {snf:10,tf:30,sf:1} (net map)
 *   element 15 = bool true         (is_official)
 *   element 17 = str "VA:fyz64"    (sessionId)
 *   element 18 = str "round-197"   (roundId)
 *   element 19 = uint 240000       (gameTimer ms)
 *   element 21 = uint 1            (gameState)
 */
static const uint8_t CAPTURED_INIT[] = {
    0xdc, 0x00, 0x17, 0xa4, 0x69, 0x6e, 0x69, 0x74, 0x00, 0x00, 0x00, 0x00, 0x90, 0xc0,
    0x80, 0xc0, 0xc0, 0xc0, 0xa0, 0x81, 0xa3, 0x67, 0x6f, 0x72, 0x01, 0x83, 0xa3, 0x73,
    0x6e, 0x66, 0x0a, 0xa2, 0x74, 0x66, 0x1e, 0xa2, 0x73, 0x66, 0x01, 0x00, 0xc3, 0xc2,
    0xc2, 0xa8, 0x56, 0x41, 0x3a, 0x66, 0x79, 0x7a, 0x36, 0x34, 0xa9, 0x72, 0x6f, 0x75,
    0x6e, 0x64, 0x2d, 0x31, 0x39, 0x37, 0xce, 0x00, 0x03, 0xa9, 0x80, 0xc0, 0x01, 0x00,
    0x00
};

static int captured_init_test(void) {
    MpRd r;
    r.data = CAPTURED_INIT;
    r.len = sizeof(CAPTURED_INIT) - 2; /* strip the 2-byte S2C trailer */
    r.pos = 0;
    MpTree tree;
    memset(&tree, 0, sizeof(tree));
    size_t root = mp_tree_read(&tree, &r, 0);
    int fail = 0;
    if (tree.err) {
        fprintf(stderr, "selftest: captured init decode error\n");
        mp_tree_free(&tree);
        return -1;
    }
    const MpNode *rn = &tree.nodes[root];
    if (rn->kind != MPV_ARRAY || rn->count != 23) {
        fprintf(stderr, "selftest: captured init root kind=%d count=%zu, want array 23\n",
                (int)rn->kind, rn->count);
        fail = 1;
    }
    if (!fail) {
        if (!mp_str_eq(node_child(&tree, rn, 0), "init")) {
            fprintf(stderr, "selftest: captured init wire name mismatch\n");
            fail = 1;
        }
    }
    /* element N maps to node_child(rn, N). */
    /* The frame is ["init", arg0, arg1, ...], so frame element N+1 is arg N. */
    struct {
        size_t idx;
        int kind;
        const char *str;
        double num;
    } checks[] = {
        {1, MPV_UINT, NULL, 0},          /* arg0  map_index */
        {5, MPV_ARRAY, NULL, 0},         /* arg4  teamScores */
        {7, MPV_MAP, NULL, 0},           /* arg6  lobby config */
        {11, MPV_STR, "", 0},            /* arg10 map_hash */
        {12, MPV_MAP, NULL, 0},          /* arg11 syncData {gor:1} */
        {13, MPV_MAP, NULL, 0},          /* arg12 net map {snf,tf,sf} */
        {15, MPV_BOOL, NULL, 1},         /* arg14 is_official */
        {18, MPV_STR, "VA:fyz64", 0},    /* arg17 sessionId */
        {19, MPV_STR, "round-197", 0},   /* arg18 roundId */
        {20, MPV_UINT, NULL, 240000},    /* arg19 gameTimer */
        {22, MPV_UINT, NULL, 1},         /* arg21 gameState */
    };
    for (size_t i = 0; i < sizeof(checks) / sizeof(checks[0]); i++) {
        const MpNode *n = node_child(&tree, rn, checks[i].idx);
        if (!n) {
            fprintf(stderr, "selftest: captured init element %zu missing\n", checks[i].idx);
            fail = 1;
            continue;
        }
        if ((int)n->kind != checks[i].kind) {
            fprintf(stderr, "selftest: captured init element %zu kind=%d, want %d\n",
                    checks[i].idx, (int)n->kind, checks[i].kind);
            fail = 1;
            continue;
        }
        if (checks[i].str) {
            if (!mp_str_eq(n, checks[i].str)) {
                char got[80];
                mp_str_copy(n, got, sizeof(got));
                fprintf(stderr, "selftest: captured init element %zu str = \"%s\", want \"%s\"\n",
                        checks[i].idx, got, checks[i].str);
                fail = 1;
            }
        }
        if (checks[i].num != 0.0 || checks[i].kind == MPV_UINT) {
            double got = mp_num(n, -999);
            if (got != checks[i].num) {
                fprintf(stderr, "selftest: captured init element %zu num = %g, want %g\n",
                        checks[i].idx, got, checks[i].num);
                fail = 1;
            }
        }
    }
    /* Nested map lookup: syncData must expose the "gor" key with value 1. */
    if (!fail) {
        const MpNode *sync = node_child(&tree, rn, 12);
        const MpNode *k = node_child(&tree, sync, 0);
        const MpNode *v = node_child(&tree, sync, 1);
        if (!mp_str_eq(k, "gor") || mp_num(v, -1) != 1) {
            fprintf(stderr, "selftest: syncData map lookup failed\n");
            fail = 1;
        }
    }
    mp_tree_free(&tree);
    if (!fail) fprintf(stderr, "selftest: captured init frame decode OK\n");
    return fail ? -1 : 0;
}

static int ctrl_self_test(void) {
    char clean[CTRL_CHAT_MAX + 1];
    size_t cl = ctrl_sanitize_chat("  hello\x01world\n  ", clean, sizeof(clean));
    if (cl != 10 || strcmp(clean, "helloworld") != 0) {
        fprintf(stderr, "ctrl_self_test: sanitize failed got '%s' (%zu)\n", clean, cl);
        return 1;
    }
    char long_in[120];
    memset(long_in, 'a', sizeof(long_in) - 1);
    long_in[sizeof(long_in) - 1] = '\0';
    cl = ctrl_sanitize_chat(long_in, clean, sizeof(clean));
    if (cl != CTRL_CHAT_MAX) {
        fprintf(stderr, "ctrl_self_test: max len failed got %zu\n", cl);
        return 1;
    }

    char tmpdir[] = "/tmp/kn_ctrl_test_XXXXXX";
    if (!mkdtemp(tmpdir)) {
        fprintf(stderr, "ctrl_self_test: mkdtemp failed\n");
        return 1;
    }
    setenv("KR_CTRL_DIR", tmpdir, 1);

    KrState st;
    memset(&st, 0, sizeof(st));
    st.ctrl_fd = -1;
    st.self_sid = -1;
    st.self_peer_idx = -1;
    st.manual_move_dir = -1;
    ctrl_sock_open(&st);
    if (st.ctrl_fd < 0) {
        fprintf(stderr, "ctrl_self_test: ctrl_sock_open failed\n");
        rmdir(tmpdir);
        return 1;
    }

    int tx = socket(AF_UNIX, SOCK_DGRAM, 0);
    struct sockaddr_un sun;
    memset(&sun, 0, sizeof(sun));
    sun.sun_family = AF_UNIX;
    size_t sp_len = strlen(st.ctrl_sock_path);
    if (sp_len >= sizeof(sun.sun_path)) {
        ctrl_sock_close(&st);
        rmdir(tmpdir);
        return 1;
    }
    memcpy(sun.sun_path, st.ctrl_sock_path, sp_len + 1);
    const char *m1 = "TAKEOVER 1";
    const char *m2 = "INPUT 500 9000 3 1 0 1 1 0";
    if (tx < 0 ||
        sendto(tx, m1, strlen(m1), 0, (struct sockaddr *)&sun, sizeof(sun)) < 0 ||
        sendto(tx, m2, strlen(m2), 0, (struct sockaddr *)&sun, sizeof(sun)) < 0) {
        fprintf(stderr, "ctrl_self_test: sendto failed: %s\n", strerror(errno));
        if (tx >= 0) close(tx);
        ctrl_sock_close(&st);
        rmdir(tmpdir);
        return 1;
    }
    close(tx);

    ctrl_drain(&st, NULL);
    if (st.manual_control != 1 || st.manual_move_dir != 3 || st.manual_jump != 1 ||
        st.manual_crouch != 0 || st.manual_shoot != 1 || st.manual_ads != 1 ||
        st.manual_reload != 0) {
        fprintf(stderr, "ctrl_self_test: INPUT parse mismatch\n");
        ctrl_sock_close(&st);
        rmdir(tmpdir);
        return 1;
    }
    if (fabs(st.manual_pitch - KN_HALF_PI) > 1e-6) {
        fprintf(stderr, "ctrl_self_test: pitch clamp failed got %.6f\n", st.manual_pitch);
        ctrl_sock_close(&st);
        rmdir(tmpdir);
        return 1;
    }
    if (fabs(st.manual_yaw - 0.5) > 1e-6) {
        fprintf(stderr, "ctrl_self_test: yaw accum failed got %.6f\n", st.manual_yaw);
        ctrl_sock_close(&st);
        rmdir(tmpdir);
        return 1;
    }

    st.manual_last_mono = now_monotonic() - (CTRL_WATCHDOG_S + 0.5);
    ctrl_drain(&st, NULL);
    if (st.manual_control != 0) {
        fprintf(stderr, "ctrl_self_test: watchdog failed to expire\n");
        ctrl_sock_close(&st);
        rmdir(tmpdir);
        return 1;
    }

    ctrl_sock_close(&st);
    rmdir(tmpdir);
    unsetenv("KR_CTRL_DIR");
    return 0;
}

static int client_parity_self_test(void) {
    const char *sample_html =
        "<script src=\"./libs/frvr-sdk.min.js?build=P2UQp\"></script>"
        "<script>window.version=\"7.2.5\";</script>"
        "<script type=\"module\" src=\"./static/index-BR9WVCG7.js\"></script>";
    char build[64], ver[32], bundle[256];
    kr_extract_html_meta(sample_html, build, sizeof(build), ver, sizeof(ver), bundle,
                         sizeof(bundle));
    if (strcmp(build, "P2UQp") != 0 || strcmp(ver, "7.2.5") != 0 ||
        strcmp(bundle, "https://krunker.io/static/index-BR9WVCG7.js") != 0) {
        fprintf(stderr, "client_parity_self_test: html meta mismatch build='%s' ver='%s' bundle='%s'\n",
                build, ver, bundle);
        return 1;
    }

    const char *sample_gl =
        "{\"games\":[[\"SV:abc12\",\"us-ca-sv\",3,8,{\"c\":0,\"v\":\"0QqL4WfzFekBNWPZM9Pkjy5yhF6y0ZOP\"},0]]}";
    char vid[128];
    if (kr_extract_version_from_gamelist(sample_gl, vid, sizeof(vid)) != 0 ||
        strcmp(vid, "0QqL4WfzFekBNWPZM9Pkjy5yhF6y0ZOP") != 0) {
        fprintf(stderr, "client_parity_self_test: game-list version mismatch got '%s'\n", vid);
        return 1;
    }

    const char *sample_seek =
        "{\"gameId\":\"SV:ldw3z\",\"host\":\"us-ca-sv-1.krunker.io\",\"port\":3000,"
        "\"wsPort\":443,\"wsPath\":\"/ws2\",\"clientKey\":\"ck-abc\"}";
    KrLobbyMeta lm;
    if (kr_parse_seek_lobby_meta(sample_seek, &lm) != 0 ||
        strcmp(lm.game_id, "SV:ldw3z") != 0 ||
        strcmp(lm.host, "us-ca-sv-1.krunker.io") != 0 ||
        lm.port != 3000 || lm.ws_port != 443 ||
        strcmp(lm.path, "/ws2") != 0 ||
        strcmp(lm.client_key, "ck-abc") != 0) {
        fprintf(stderr, "client_parity_self_test: seek lobby parse mismatch\n");
        return 1;
    }

    char wurl[1024], whost[256], wpath[512];
    int wport = 0;
    kr_build_ws_url_from_lobby(&lm, "tok123", 0, wurl, sizeof(wurl), whost, sizeof(whost), &wport,
                               wpath, sizeof(wpath));
    if (wport != 443 || strcmp(whost, "us-ca-sv-1.krunker.io") != 0 ||
        strcmp(wpath, "/ws2?gameId=SV%3Aldw3z&clientKey=ck-abc&at=tok123&luau=2") != 0 ||
        strcmp(wurl, "wss://us-ca-sv-1.krunker.io:443/ws2?gameId=SV%3Aldw3z&clientKey=ck-abc&at=tok123&luau=2") != 0) {
        fprintf(stderr, "client_parity_self_test: ws url mismatch got '%s'\n", wurl);
        return 1;
    }

    /* Session file self-test: KEY=VALUE parsing, host cookie routing, EGRESS_HINT=direct. */
    {
        char tmp_tmpl[] = "/tmp/kn_sess_test_XXXXXX";
        int sfd = mkstemp(tmp_tmpl);
        if (sfd < 0) {
            fprintf(stderr, "client_parity_self_test: mkstemp failed\n");
            return 1;
        }
        const char *sample_env =
            "# comment\n"
            "COOKIE=\"cf_clearance=abc123; foo=bar\"\n"
            "MATCHMAKER_COOKIE=cf_clearance=mm456\n"
            "ACCESS_TOKEN=at_tok\n"
            "VALIDATION_TOKEN=vt_tok\n"
            "CLIENT_KEY=ck_key\n"
            "DATA_QUERY='{\"v\":\"ver123\"}'\n"
            "CLIENT_VERSION_ID=ver123\n"
            "CLIENT_BUILD=P2UQp\n"
            "EGRESS_HINT=direct\n";
        ssize_t sw = write(sfd, sample_env, strlen(sample_env));
        close(sfd);
        if (sw != (ssize_t)strlen(sample_env)) {
            unlink(tmp_tmpl);
            fprintf(stderr, "client_parity_self_test: write failed\n");
            return 1;
        }
        KrConfig scfg;
        memset(&scfg, 0, sizeof(scfg));
        int lrc = load_session_file(&scfg, tmp_tmpl);
        unlink(tmp_tmpl);
        if (lrc != 0 || !scfg.session_loaded ||
            strcmp(scfg.session_cookie, "cf_clearance=abc123; foo=bar") != 0 ||
            strcmp(scfg.matchmaker_cookie, "cf_clearance=mm456") != 0 ||
            strcmp(scfg.access_token, "at_tok") != 0 ||
            strcmp(scfg.validation_token, "vt_tok") != 0 ||
            strcmp(scfg.session_client_key, "ck_key") != 0 ||
            strcmp(scfg.data_query, "{\"v\":\"ver123\"}") != 0 ||
            strcmp(scfg.client_version_id, "ver123") != 0 ||
            strcmp(scfg.client_build, "P2UQp") != 0 ||
            strcmp(scfg.egress_hint, "direct") != 0) {
            fprintf(stderr, "client_parity_self_test: session_file parse mismatch\n");
            return 1;
        }
        const char *mm_c = session_cookie_for_host(&scfg, "matchmaker.krunker.io");
        const char *kr_c = session_cookie_for_host(&scfg, "krunker.io");
        const char *lb_c = session_cookie_for_host(&scfg, "us-ca-sv-1.krunker.io");
        if (!mm_c || strcmp(mm_c, "cf_clearance=mm456") != 0 ||
            !kr_c || strcmp(kr_c, "cf_clearance=abc123; foo=bar") != 0 ||
            !lb_c || strcmp(lb_c, "cf_clearance=abc123; foo=bar") != 0) {
            fprintf(stderr, "client_parity_self_test: session host cookie routing mismatch\n");
            return 1;
        }
    }

    /* Command line precedence: a token given on the command line survives a
     * session file reload, a token only the file has is loaded, and the
     * session file never overrides an explicit region. */
    {
        char tmp_tmpl[] = "/tmp/kn_prec_test_XXXXXX";
        int sfd = mkstemp(tmp_tmpl);
        if (sfd < 0) {
            fprintf(stderr, "client_parity_self_test: mkstemp failed\n");
            return 1;
        }
        const char *sample_env =
            "ACCESS_TOKEN=file_token\n"
            "VALIDATION_TOKEN=file_vt\n"
            "CAPTCHA_TOKEN=file_ct_abc+123\n"
            "DATA_QUERY='{\"v\":\"file\"}'\n"
            "REGION=eu-fra\n"
            "CLIENT_KEY=file_key\n";
        ssize_t sw = write(sfd, sample_env, strlen(sample_env));
        close(sfd);
        if (sw != (ssize_t)strlen(sample_env)) {
            unlink(tmp_tmpl);
            fprintf(stderr, "client_parity_self_test: write failed\n");
            return 1;
        }
        KrConfig pcfg;
        memset(&pcfg, 0, sizeof(pcfg));
        snprintf(pcfg.access_token, sizeof(pcfg.access_token), "%s", "cli_token");
        snprintf(pcfg.validation_token, sizeof(pcfg.validation_token), "%s", "cli_vt");
        pcfg.cli_set_mask = KR_CLI_SET_ACCESS_TOKEN | KR_CLI_SET_VALIDATION_TOKEN;
        if (load_session_file(&pcfg, tmp_tmpl) != 0) {
            unlink(tmp_tmpl);
            fprintf(stderr, "client_parity_self_test: precedence load failed\n");
            return 1;
        }
        unlink(tmp_tmpl);
        if (strcmp(pcfg.access_token, "cli_token") != 0 ||
            strcmp(pcfg.validation_token, "cli_vt") != 0) {
            fprintf(stderr, "client_parity_self_test: command line token was overwritten\n");
            return 1;
        }
        if (strcmp(pcfg.data_query, "{\"v\":\"file\"}") != 0) {
            fprintf(stderr, "client_parity_self_test: file data_query not loaded\n");
            return 1;
        }
        if (strcmp(pcfg.region, "eu-fra") != 0) {
            fprintf(stderr, "client_parity_self_test: file region not loaded\n");
            return 1;
        }
        if (strcmp(pcfg.session_client_key, "file_key") != 0) {
            fprintf(stderr, "client_parity_self_test: file client key not loaded\n");
            return 1;
        }
        if (strcmp(pcfg.captcha_token, "file_ct_abc+123") != 0) {
            fprintf(stderr, "client_parity_self_test: file captcha_token not loaded\n");
            return 1;
        }
    }

    /* seek-game URL construction: captchaToken is URL-encoded when present
     * and omitted when absent. */
    {
        char surl[8192];
        (void)kr_build_seek_game_url("https://matchmaker.krunker.io", "us-nj", "NY:t3bo2",
                                     "vt_1", "{\"v\":\"abc\"}", "1.tok+a/b=c", "jwt_1",
                                     surl, sizeof(surl));
        if (!strstr(surl, "&captchaToken=1.tok%2Ba%2Fb%3Dc") ||
            !strstr(surl, "&game=NY%3At3bo2") ||
            !strstr(surl, "&validationToken=vt_1") ||
            !strstr(surl, "&accessToken=jwt_1")) {
            fprintf(stderr, "client_parity_self_test: seek-game captchaToken URL mismatch\n");
            return 1;
        }
        (void)kr_build_seek_game_url("https://matchmaker.krunker.io", "us-nj", NULL,
                                     "vt_1", "{\"v\":\"abc\"}", "", "jwt_1",
                                     surl, sizeof(surl));
        if (strstr(surl, "captchaToken=")) {
            fprintf(stderr, "client_parity_self_test: empty captchaToken should be omitted\n");
            return 1;
        }
    }

    /* Redaction: a matchmaker body that carries a token must not carry it
     * into the log line, and the length must stay visible. */
    {
        char red[256];
        const char *body =
            "{\"gameId\":\"SV:abc12\",\"accessToken\":\"secret-token-value\",\"clientKey\":\"ck-xyz\"}";
        kr_redact_body(body, red, sizeof(red));
        if (strstr(red, "secret-token-value") || strstr(red, "ck-xyz")) {
            fprintf(stderr, "client_parity_self_test: redaction leaked a secret\n");
            return 1;
        }
        if (!strstr(red, "<redacted:") || !strstr(red, "SV:abc12")) {
            fprintf(stderr, "client_parity_self_test: redaction shape mismatch\n");
            return 1;
        }
    }

    /* Egress mode resolution: proxy defaults to warp, conflicts with session
     * EGRESS_HINT=direct are refused instead of collapsing onto one IP, and
     * proxy credentials are redacted before logging. */
    {
        char ered[256];
        kr_redact_proxy_url("http://user123:pass456@127.0.0.1:51680", ered, sizeof(ered));
        if (strstr(ered, "user123") || strstr(ered, "pass456") ||
            !strstr(ered, "127.0.0.1:51680")) {
            fprintf(stderr, "client_parity_self_test: proxy credential redaction failed\n");
            return 1;
        }

        KrConfig ecfg;
        char ebuf[256];
        memset(&ecfg, 0, sizeof(ecfg));
        ecfg.use_proxy = 1;
        ecfg.proxy_url = "socks5h://127.0.0.1:11101";
        ecfg.session_loaded = 1;
        snprintf(ecfg.egress_hint, sizeof(ecfg.egress_hint), "direct");
        if (kr_resolve_egress_mode(&ecfg, ebuf, sizeof(ebuf)) == 0 || !ecfg.use_proxy) {
            fprintf(stderr, "client_parity_self_test: EGRESS_HINT conflict was not refused\n");
            return 1;
        }

        memset(&ecfg, 0, sizeof(ecfg));
        ecfg.use_proxy = 1;
        ecfg.proxy_url = "socks5h://127.0.0.1:11101";
        if (kr_resolve_egress_mode(&ecfg, ebuf, sizeof(ebuf)) != 0 ||
            strcmp(ecfg.egress_mode, "warp") != 0 || !ecfg.use_proxy) {
            fprintf(stderr, "client_parity_self_test: proxy did not default to warp\n");
            return 1;
        }

        memset(&ecfg, 0, sizeof(ecfg));
        ecfg.use_proxy = 1;
        ecfg.proxy_url = "socks5h://127.0.0.1:11101";
        snprintf(ecfg.egress_mode, sizeof(ecfg.egress_mode), "direct");
        if (kr_resolve_egress_mode(&ecfg, ebuf, sizeof(ebuf)) != 0 || ecfg.use_proxy != 0 ||
            ecfg.proxy_url != NULL) {
            fprintf(stderr, "client_parity_self_test: explicit direct override failed\n");
            return 1;
        }
    }
    return 0;
}

static int shard_rollover_self_test(void) {
    char tmpdir[] = "/tmp/kn_shard_test_XXXXXX";
    if (!mkdtemp(tmpdir)) {
        fprintf(stderr, "shard_rollover_self_test: mkdtemp failed\n");
        return 1;
    }

    char init_path[512];
    snprintf(init_path, sizeof(init_path), "%s/krunker_c11_krunker_1700000000_p42.jsonl", tmpdir);

    KrState st;
    memset(&st, 0, sizeof(st));
    st.live_fd = -1;
    st.ctrl_fd = -1;
    st.shard.seg_max_bytes = 512;
    st.shard.total_max_bytes = 16384;

    if (shard_open(&st, init_path, "") != 0) {
        fprintf(stderr, "shard_rollover_self_test: shard_open failed\n");
        rmdir(tmpdir);
        return 1;
    }

    const int n_lines = 40;
    size_t expected_bytes = 0;
    char pad[65];
    memset(pad, 'x', 64);
    pad[64] = '\0';
    for (int i = 0; i < n_lines; i++) {
        char line[160];
        int ln = snprintf(line, sizeof(line), "{\"seq\":%04d,\"pad\":\"%s\"}\n", i, pad);
        if (ln <= 0 || (size_t)ln >= sizeof(line)) {
            fprintf(stderr, "shard_rollover_self_test: snprintf failed\n");
            shard_close(&st);
            rmdir(tmpdir);
            return 1;
        }
        shard_write_line(&st, line, (size_t)ln, 0);
        expected_bytes += (size_t)ln;
    }
    shard_close(&st);

    if (st.shard.failed || st.shard.dropped != 0 || st.shard.segments_opened < 3 ||
        st.shard.total_bytes != expected_bytes || st.shard.records != (uint64_t)n_lines) {
        fprintf(stderr,
                "shard_rollover_self_test: writer state mismatch failed=%d dropped=%llu segs=%u "
                "bytes=%zu expected=%zu records=%llu\n",
                st.shard.failed, (unsigned long long)st.shard.dropped, st.shard.segments_opened,
                st.shard.total_bytes, expected_bytes, (unsigned long long)st.shard.records);
        return 1;
    }

    struct dirent **ents = NULL;
    int n_ents = scandir(tmpdir, &ents, NULL, alphasort);
    if (n_ents < 0) {
        fprintf(stderr, "shard_rollover_self_test: scandir failed\n");
        return 1;
    }

    int seg_count = 0;
    int seen_seq = 0;
    size_t disk_bytes = 0;
    int fail = 0;
    for (int i = 0; i < n_ents; i++) {
        const char *name = ents[i]->d_name;
        size_t nlen = strlen(name);
        if (nlen > 6 && strcmp(name + nlen - 6, ".jsonl") == 0) {
            if (seg_count == 0 && strcmp(name, "krunker_c11_krunker_1700000000_p42.jsonl") != 0) {
                fprintf(stderr, "shard_rollover_self_test: first sorted segment wrong: %s\n", name);
                fail = 1;
            }
            seg_count++;
            char full[768];
            snprintf(full, sizeof(full), "%s/%s", tmpdir, name);
            FILE *fp = fopen(full, "rb");
            if (!fp) {
                fprintf(stderr, "shard_rollover_self_test: fopen %s failed\n", full);
                fail = 1;
            } else {
                char buf[256];
                while (fgets(buf, sizeof(buf), fp)) {
                    size_t bl = strlen(buf);
                    disk_bytes += bl;
                    int got_seq = -1;
                    if (sscanf(buf, "{\"seq\":%d,", &got_seq) != 1 || got_seq != seen_seq) {
                        fprintf(stderr,
                                "shard_rollover_self_test: line order mismatch in %s got=%d want=%d\n",
                                name, got_seq, seen_seq);
                        fail = 1;
                    }
                    seen_seq++;
                }
                fclose(fp);
            }
            unlink(full);
        }
        free(ents[i]);
    }
    free(ents);

    if (seg_count != (int)st.shard.segments_opened || seen_seq != n_lines ||
        disk_bytes != expected_bytes) {
        fprintf(stderr,
                "shard_rollover_self_test: readback mismatch segs=%d/%u seq=%d/%d bytes=%zu/%zu\n",
                seg_count, st.shard.segments_opened, seen_seq, n_lines, disk_bytes, expected_bytes);
        fail = 1;
    }

    /* Verify explicit total-limit handling sets limit_hit and failed. */
    memset(&st, 0, sizeof(st));
    st.live_fd = -1;
    st.ctrl_fd = -1;
    st.shard.seg_max_bytes = 256;
    st.shard.total_max_bytes = 600;
    char lim_path[512];
    snprintf(lim_path, sizeof(lim_path), "%s/lim.jsonl", tmpdir);
    if (shard_open(&st, lim_path, "{\"ev\":\"meta\"") != 0) {
        fprintf(stderr, "shard_rollover_self_test: limit shard_open failed\n");
        rmdir(tmpdir);
        return 1;
    }
    for (int i = 0; i < 20; i++) {
        char line[160];
        int ln = snprintf(line, sizeof(line), "{\"seq\":%04d,\"pad\":\"%s\"}\n", i, pad);
        shard_write_line(&st, line, (size_t)ln, 0);
    }
    shard_close(&st);
    if (!st.shard.limit_hit || !st.shard.failed || st.shard.dropped == 0) {
        fprintf(stderr,
                "shard_rollover_self_test: total limit not triggered (limit_hit=%d failed=%d "
                "dropped=%llu)\n",
                st.shard.limit_hit, st.shard.failed, (unsigned long long)st.shard.dropped);
        fail = 1;
    }
    n_ents = scandir(tmpdir, &ents, NULL, alphasort);
    if (n_ents >= 0) {
        for (int i = 0; i < n_ents; i++) {
            const char *name = ents[i]->d_name;
            size_t nlen = strlen(name);
            if (nlen > 6 && strcmp(name + nlen - 6, ".jsonl") == 0) {
                char full[768];
                snprintf(full, sizeof(full), "%s/%s", tmpdir, name);
                unlink(full);
            }
            free(ents[i]);
        }
        free(ents);
    }
    rmdir(tmpdir);
    return fail;
}

static int run_self_test(void) {
    if (mp_roundtrip_test() != 0) return 1;
    if (ahnum_test() != 0) return 1;
    if (captured_init_test() != 0) return 1;
    if (ctrl_self_test() != 0) return 1;
    if (client_parity_self_test() != 0) return 1;
    if (shard_rollover_self_test() != 0) return 1;
    fprintf(stderr,
            "kn_krunker self-test: OK (msgpack roundtrip, ahNum trailer, captured init frame, ctrl socket, client parity, shard rollover)\n");
    return 0;
}

/* Dump the ENTER_GAME payload bytes without touching the network.
 *
 * The public lobby answers "fe" (FAILED_TO_ENTER) when the enter payload
 * shape is wrong, and the only way to prove our bytes match the shipped
 * client is to have both sides print the same frame. This prints the
 * msgpack bytes of ["en", <35 element array>, 11 flags] as hex on stderr. */
static int dump_enter_payload(const char *name) {
    MpBuf tb;
    mp_buf_init(&tb, 512);
    int n = build_enter_payload(&tb, 1, name);
    if (n < 0) {
        mp_buf_free(&tb);
        fprintf(stderr, "dump-enter: failed to build payload\n");
        return 1;
    }
    fprintf(stderr, "EN_BYTES ");
    for (int i = 0; i < n; i++) fprintf(stderr, "%02x", tb.buf[i]);
    fprintf(stderr, "\n");
    mp_buf_free(&tb);
    return 0;
}

/* ------------------------------------------------------------------ */
/* main                                                                */
/* ------------------------------------------------------------------ */

static void usage(const char *argv0) {
    fprintf(stderr,
            "usage: %s --url ws://HOST:PORT/PATH [options]\n"
            "  --http-base URL       matchmaker base for seek-game (e.g. http://127.0.0.1:18084)\n"
            "  --region R           matchmaker region (default us-nj)\n"
            "  --access-token T      crucible accessToken for the public matchmaker\n"
            "  --validation-token T  matchmaker validationToken\n"
            "  --captcha-token T     single-use matchmaker captchaToken\n"
            "  --captcha-bridge PATH executable printing a fresh captchaToken (or JSON) per seek\n"
            "  --data-query Q        matchmaker dataQuery blob\n"
            "  --dry-run             prove the session values: run the token and seek-game\n"
            "                        requests, print the headers and the responses, and never\n"
            "                        open the game WebSocket\n"
            "  --generate-token      GET /generate-token, print the ticket and exit\n"
            "  --anonymous-login     get a crucible anonymous accessToken first\n"
            "  --public              full public path: login, token, seek-game, join\n"
            "  --session-file PATH   load KEY=VALUE session env (default /home/dev/src/krunkbots/c/kn_session.env when readable)\n"
            "  --test-ws PATH        dial the ws url with this path, skip the matchmaker\n"
            "  --warp-pool FILE      pick a healthy WARP egress member from FILE\n"
            "  --crucible-base URL   crucible base (default https://crucible.frvr.com)\n"
            "  --game-id ID          pin the game id instead of calling seek-game\n"
            "  --game ID             request a specific gameId via seek-game\n"
            "  --sticky              lock onto the first lobby and rejoin it on close\n"
            "  --sticky-game ID      target ONE gameId and rejoin it until --duration occupancy\n"
            "  --sticky-max-sessions N  max rejoin sessions in sticky mode (default 16)\n"
            "  --sticky-session-cap S   optional per-session cap in seconds (0 = unlimited)\n"
            "  --no-input            diagnostic: suppress C2S q input frames\n"
            "  --no-heartbeat        diagnostic: suppress C2S po heartbeat replies\n"
            "  --proxy URL           HTTP CONNECT proxy (e.g. http://user:pass@127.0.0.1:51680)\n"
            "  --use-proxy           route through --proxy\n"
            "  --egress-mode MODE    warp|direct (overrides session EGRESS_HINT; defaults to warp\n"
            "                        when a proxy or warp pool is configured)\n"
            "  --out-dir DIR         shard output directory\n"
            "  --summary-out FILE    summary JSON path\n"
            "  --name NAME           in-game player name\n"
            "  --title krunk|krunker  title profile (default krunker)\n"
            "  --class N             class index for the C2S en packet (default 1)\n"
            "  --duration S          session seconds (default 30)\n"
            "  --trace               dump decoded S2C frame layouts to stderr\n"
            "  --self-test           run local self tests and exit\n",
            argv0);
}

int main(int argc, char **argv) {
    /* Ensure SIGTERM/SIGINT are never blocked or ignored if inherited from a parent daemon. */
    {
        sigset_t empty_mask;
        sigemptyset(&empty_mask);
        sigprocmask(SIG_SETMASK, &empty_mask, NULL);
        signal(SIGTERM, SIG_DFL);
        signal(SIGINT, SIG_DFL);
        signal(SIGPIPE, SIG_IGN);
    }
    g_ah_trace = (getenv("KN_AH_TRACE") != NULL) ? 1 : 0;
    KrConfig cfg;
    memset(&cfg, 0, sizeof(cfg));
    cfg.ws_url = NULL;
    cfg.http_base = NULL;
    cfg.proxy_url = NULL;
    cfg.out_dir = "/var/tmp/krunk-data/sleeper/c11_krunker";
    cfg.game_id = NULL;
    cfg.name = "krunkbots_c11";
    cfg.summary_out = NULL;
    cfg.title = "krunker";
    cfg.profile_id = TITLE_PROFILE_KRUNKER;
    cfg.class_index = 1;
    cfg.duration_s = 30.0;
    int self_test = 0;

    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "--self-test") == 0) {
            self_test = 1;
        } else if (strcmp(argv[i], "--dump-enter") == 0) {
            return dump_enter_payload("krunkbots_c11");
        } else if (strcmp(argv[i], "--url") == 0 && i + 1 < argc) {
            cfg.ws_url = argv[++i];
        } else if (strcmp(argv[i], "--http-base") == 0 && i + 1 < argc) {
            cfg.http_base = argv[++i];
        } else if (strcmp(argv[i], "--game-id") == 0 && i + 1 < argc) {
            cfg.game_id = argv[++i];
        } else if (strcmp(argv[i], "--game") == 0 && i + 1 < argc) {
            snprintf(cfg.target_game_id, sizeof(cfg.target_game_id), "%s", argv[++i]);
        } else if (strcmp(argv[i], "--sticky") == 0) {
            cfg.sticky_mode = 1;
        } else if (strcmp(argv[i], "--sticky-game") == 0 && i + 1 < argc) {
            cfg.sticky_mode = 1;
            snprintf(cfg.target_game_id, sizeof(cfg.target_game_id), "%s", argv[++i]);
        } else if (strcmp(argv[i], "--sticky-max-sessions") == 0 && i + 1 < argc) {
            cfg.sticky_max_sessions = atoi(argv[++i]);
        } else if (strcmp(argv[i], "--sticky-session-cap") == 0 && i + 1 < argc) {
            cfg.sticky_session_cap_s = atof(argv[++i]);
        } else if (strcmp(argv[i], "--no-input") == 0) {
            cfg.no_input = 1;
        } else if (strcmp(argv[i], "--no-heartbeat") == 0) {
            cfg.no_heartbeat = 1;
        } else if (strcmp(argv[i], "--proxy") == 0 && i + 1 < argc) {
            cfg.proxy_url = argv[++i];
            /* Record the proxy for the shard attribution, so the sidecar
             * header says which egress produced the data even when the
             * client was started with an explicit --proxy instead of the
             * pool. */
            snprintf(cfg.selected_proxy, sizeof(cfg.selected_proxy), "%s",
                     cfg.proxy_url ? cfg.proxy_url : "");
            if (cfg.selected_egress[0] == '\0') {
                /* The egress IP is not known until the pool picks one. When
                 * the caller gave a proxy explicitly there is no pool entry,
                 * so record the proxy endpoint itself as the egress label. */
                snprintf(cfg.selected_egress, sizeof(cfg.selected_egress), "%s",
                         cfg.proxy_url ? cfg.proxy_url : "");
            }
        } else if (strcmp(argv[i], "--use-proxy") == 0) {
            cfg.use_proxy = 1;
        } else if (strcmp(argv[i], "--egress-mode") == 0 && i + 1 < argc) {
            snprintf(cfg.egress_mode, sizeof(cfg.egress_mode), "%s", argv[++i]);
        } else if (strcmp(argv[i], "--out-dir") == 0 && i + 1 < argc) {
            cfg.out_dir = argv[++i];
        } else if (strcmp(argv[i], "--summary-out") == 0 && i + 1 < argc) {
            cfg.summary_out = argv[++i];
        } else if (strcmp(argv[i], "--name") == 0 && i + 1 < argc) {
            cfg.name = argv[++i];
        } else if (strcmp(argv[i], "--title") == 0 && i + 1 < argc) {
            const char *t = argv[++i];
            if (strcmp(t, "krunk") == 0 || strcmp(t, "krunk.io") == 0) {
                cfg.title = "krunk";
                cfg.profile_id = TITLE_PROFILE_KRUNK;
            } else if (strcmp(t, "krunker") == 0 || strcmp(t, "krunker.io") == 0) {
                cfg.title = "krunker";
                cfg.profile_id = TITLE_PROFILE_KRUNKER;
            } else {
                fprintf(stderr, "error: --title must be krunk or krunker\n");
                return 1;
            }
        } else if (strcmp(argv[i], "--class") == 0 && i + 1 < argc) {
            cfg.class_index = atoi(argv[++i]);
        } else if (strcmp(argv[i], "--trace") == 0) {
            cfg.trace = 1;
        } else if (strcmp(argv[i], "--generate-token") == 0) {
            cfg.generate_token = 1;
        } else if (strcmp(argv[i], "--anonymous-login") == 0) {
            cfg.anonymous_login = 1;
        } else if (strcmp(argv[i], "--public") == 0) {
            cfg.public_mode = 1;
        } else if (strcmp(argv[i], "--session-file") == 0 && i + 1 < argc) {
            cfg.session_file_explicit = 1;
            snprintf(cfg.session_file, sizeof(cfg.session_file), "%s", argv[++i]);
        } else if (strcmp(argv[i], "--warp-pool") == 0 && i + 1 < argc) {
            cfg.warp_pool_enabled = 1;
            snprintf(cfg.warp_pool_path, sizeof(cfg.warp_pool_path), "%s", argv[++i]);
        } else if (strcmp(argv[i], "--test-ws") == 0 && i + 1 < argc) {
            cfg.test_ws = 1;
            snprintf(cfg.test_ws_path, sizeof(cfg.test_ws_path), "%s", argv[++i]);
        } else if (strcmp(argv[i], "--crucible-base") == 0 && i + 1 < argc) {
            snprintf(cfg.crucible_base, sizeof(cfg.crucible_base), "%s", argv[++i]);
    } else if (strcmp(argv[i], "--region") == 0 && i + 1 < argc) {
        snprintf(cfg.region, sizeof(cfg.region), "%s", argv[++i]);
        cfg.cli_set_mask |= KR_CLI_SET_REGION;
    } else if (strcmp(argv[i], "--access-token") == 0 && i + 1 < argc) {
        snprintf(cfg.access_token, sizeof(cfg.access_token), "%s", argv[++i]);
        cfg.cli_set_mask |= KR_CLI_SET_ACCESS_TOKEN;
    } else if (strcmp(argv[i], "--validation-token") == 0 && i + 1 < argc) {
        snprintf(cfg.validation_token, sizeof(cfg.validation_token), "%s", argv[++i]);
        cfg.cli_set_mask |= KR_CLI_SET_VALIDATION_TOKEN;
    } else if (strcmp(argv[i], "--captcha-token") == 0 && i + 1 < argc) {
        snprintf(cfg.captcha_token, sizeof(cfg.captcha_token), "%s", argv[++i]);
        cfg.cli_set_mask |= KR_CLI_SET_CAPTCHA_TOKEN;
    } else if (strcmp(argv[i], "--captcha-bridge") == 0 && i + 1 < argc) {
        snprintf(cfg.captcha_bridge, sizeof(cfg.captcha_bridge), "%s", argv[++i]);
    } else if (strcmp(argv[i], "--data-query") == 0 && i + 1 < argc) {
        snprintf(cfg.data_query, sizeof(cfg.data_query), "%s", argv[++i]);
        cfg.cli_set_mask |= KR_CLI_SET_DATA_QUERY;
    } else if (strcmp(argv[i], "--dry-run") == 0) {
        cfg.dry_run = 1;
    } else if (strcmp(argv[i], "--duration") == 0 && i + 1 < argc) {
            cfg.duration_s = atof(argv[++i]);
        } else {
            usage(argv[0]);
            return 1;
        }
    }
    if (self_test) return run_self_test();

    /* Load --session-file PATH, or default kn_session.env when readable. */
    if (cfg.session_file_explicit) {
        if (load_session_file(&cfg, cfg.session_file) != 0) {
            fprintf(stderr, "error: cannot read session file %s\n", cfg.session_file);
            return 1;
        }
    } else {
        const char *def_sess = "/home/dev/src/krunkbots/c/kn_session.env";
        if (access(def_sess, R_OK) == 0) {
            (void)load_session_file(&cfg, def_sess);
        }
    }
    if (cfg.session_loaded) {
        if (!cfg.ws_url) cfg.ws_url = "wss://krunker.io/ws";
        if (!cfg.http_base) cfg.http_base = "https://matchmaker.krunker.io";
        cfg.public_mode = 1;
    }
    {
        char egress_err[512];
        egress_err[0] = '\0';
        if (kr_resolve_egress_mode(&cfg, egress_err, sizeof(egress_err)) != 0) {
            log_msg("error: %s", egress_err);
            fprintf(stderr, "error: %s\n", egress_err);
            return 1;
        }
        char safe_proxy[256];
        kr_redact_proxy_url((cfg.use_proxy && cfg.proxy_url) ? cfg.proxy_url : NULL,
                            safe_proxy, sizeof(safe_proxy));
        log_msg("egress mode: %s proxy_in_use=%s proxy=%s warp_pool=%d session_file=%s "
                "EGRESS_HINT=%s",
                cfg.egress_mode,
                (cfg.use_proxy && cfg.proxy_url && cfg.proxy_url[0]) ? "yes" : "no",
                safe_proxy, cfg.warp_pool_enabled,
                cfg.session_loaded ? cfg.session_file : "(none)",
                (cfg.session_loaded && cfg.egress_hint[0]) ? cfg.egress_hint : "(unset)");
    }

    /* --anonymous-login: get a crucible anonymous accessToken and exit. */
    if (cfg.anonymous_login) {
        char base[512];
        snprintf(base, sizeof(base), "%s",
                 cfg.crucible_base[0] ? cfg.crucible_base : "https://crucible.frvr.com");
        char url[600];
        snprintf(url, sizeof(url), "%s/v1/auth/login", base);
        HttpResp hr;
        memset(&hr, 0, sizeof(hr));
        if (http_post_json(url, cfg.use_proxy ? cfg.proxy_url : NULL, "{\"platform\":\"anonymous\"}",
                           "https://krunker.io", &hr) != 0) {
            fprintf(stderr, "error: crucible login request failed\n");
            return 1;
        }
        if (hr.status != 200 && hr.status != 201) {
            fprintf(stderr, "error: crucible login HTTP %d\n", hr.status);
            return 1;
        }
        char token[1024];
        if (json_str(hr.body, "accessToken", token, sizeof(token)) != 0) {
            fprintf(stderr, "error: no accessToken in crucible response\n");
            return 1;
        }
        printf("%s\n", token);
        return 0;
    }

    /* Seed the RNG so the uniform random pick actually varies per bot
     * process. Without this every bot picks the same pool member, which
     * defeats the whole point of having distinct egress IPs. */
    srand((unsigned)time(NULL) ^ (unsigned)getpid() ^ (unsigned)(uintptr_t)&cfg);

    /* WARP egress pool: pick one healthy member uniformly at random, sticky
     * for the life of this bot process. */
    if (cfg.warp_pool_enabled) {
        char purl[256], pegress[64];
        if (warp_pool_pick(cfg.warp_pool_path, purl, sizeof(purl), pegress, sizeof(pegress), NULL,
                           0) == 0) {
            snprintf(cfg.proxy_url_buf, sizeof(cfg.proxy_url_buf), "%s", purl);
            snprintf(cfg.selected_proxy, sizeof(cfg.selected_proxy), "%s", purl);
            snprintf(cfg.selected_egress, sizeof(cfg.selected_egress), "%s", pegress);
            cfg.use_proxy = 1;
            cfg.proxy_url = cfg.proxy_url_buf;
            log_msg("warp pool: picked %s (egress %s)", purl, pegress);
        } else {
            log_msg("warp pool: no healthy member in %s, falling back to 127.0.0.1:51680",
                    cfg.warp_pool_path);
            snprintf(cfg.proxy_url_buf, sizeof(cfg.proxy_url_buf), "http://127.0.0.1:51680");
            cfg.use_proxy = 1;
            cfg.proxy_url = cfg.proxy_url_buf;
        }
    }

    /* --public: run the whole public matchmaker chain before the session. */
    if (cfg.public_mode) {
        char base[512];
        snprintf(base, sizeof(base), "%s",
                 cfg.http_base ? cfg.http_base : "https://matchmaker.krunker.io");
        if (!cfg.access_token[0]) {
            char cbase[512];
            snprintf(cbase, sizeof(cbase), "%s",
                     cfg.crucible_base[0] ? cfg.crucible_base : "https://crucible.frvr.com");
            char lurl[600];
            snprintf(lurl, sizeof(lurl), "%s/v1/auth/login", cbase);
            HttpResp lhr;
            memset(&lhr, 0, sizeof(lhr));
            if (http_post_json(lurl, cfg.use_proxy ? cfg.proxy_url : NULL,
                               "{\"platform\":\"anonymous\"}", "https://krunker.io", &lhr) == 0 &&
                (lhr.status == 200 || lhr.status == 201) &&
                json_str(lhr.body, "accessToken", cfg.access_token, sizeof(cfg.access_token)) == 0) {
                log_msg("public: crucible anonymous accessToken acquired");
            } else {
                log_msg("public: crucible login failed (status %d)", lhr.status);
            }
        }
        if (!cfg.validation_token[0]) {
            char turl[600];
            snprintf(turl, sizeof(turl), "%s/generate-token", base);
            HttpExtraHeaders textra;
            memset(&textra, 0, sizeof(textra));
            add_session_cookie_header(&cfg, turl, 1, &textra);
            HttpResp thr;
            memset(&thr, 0, sizeof(thr));
            if (http_get_ex(turl, cfg.use_proxy ? cfg.proxy_url : NULL,
                            textra.len ? &textra : NULL, &thr) == 0 &&
                thr.status == 200) {
                snprintf(cfg.validation_token, sizeof(cfg.validation_token), "%s", thr.body);
                char *nl = strpbrk(cfg.validation_token, "\r\n");
                if (nl) *nl = '\0';
                log_msg("public: validationToken acquired");
            } else {
                log_msg("public: generate-token failed (status %d)", thr.status);
            }
        }
        if (!cfg.data_query[0]) {
            kr_load_client_meta(&cfg);
        }
    }

    /* --generate-token: fetch a fresh matchmaker ticket and exit. The ticket
     * is "<unix>:<nonce>:<base64>"; the client sends it as the
     * validationToken query parameter. */
    if (cfg.generate_token) {
        char base[512];
        snprintf(base, sizeof(base), "%s",
                 cfg.http_base ? cfg.http_base : "https://matchmaker.krunker.io");
        char url[600];
        snprintf(url, sizeof(url), "%s/generate-token", base);
        HttpResp hr;
        memset(&hr, 0, sizeof(hr));
        if (http_get_ex(url, cfg.use_proxy ? cfg.proxy_url : NULL, NULL, &hr) != 0) {
            fprintf(stderr, "error: generate-token request failed\n");
            return 1;
        }
        if (hr.status != 200) {
            fprintf(stderr, "error: generate-token HTTP %d\n", hr.status);
            return 1;
        }
        char ticket[4096];
        snprintf(ticket, sizeof(ticket), "%s", hr.body);
        char *nl = strpbrk(ticket, "\r\n");
        if (nl) *nl = '\0';
        printf("%s\n", ticket);
        return 0;
    }
    if (!cfg.ws_url) {
        usage(argv[0]);
        return 1;
    }
    if (cfg.use_proxy && (!cfg.proxy_url || !*cfg.proxy_url)) {
        fprintf(stderr, "error: --use-proxy requires --proxy\n");
        return 1;
    }

    /* --dry-run: prove the session values work, then stop. No game server
     * is contacted, no shard is written, no lobby is joined. */
    if (cfg.dry_run) {
        return run_dry_run(&cfg);
    }

    /* Sticky lobby mode: target ONE gameId, join it, and if the server closes
     * the session before total room occupancy reaches --duration, refresh the
     * matchmaker token chain and REJOIN THE SAME gameId. If the target gameId
     * disappears from the matchmaker, matchmaker_seek_game() falls back to
     * plain seek-game and records sticky_fallback=true in the sidecar/summary. */
    if (cfg.sticky_mode) {
        double target_total_s = (cfg.duration_s > 0.0) ? cfg.duration_s : 60.0;
        long long target_ms = (long long)(target_total_s * 1000.0);
        int max_sessions = (cfg.sticky_max_sessions > 0) ? cfg.sticky_max_sessions : 16;
        cfg.room_occupancy_ms = 0;

        for (int sidx = 1; sidx <= max_sessions; sidx++) {
            long long rem_ms = target_ms - cfg.room_occupancy_ms;
            if (rem_ms <= 1000) break;
            double this_dur = (double)rem_ms / 1000.0;
            if (cfg.sticky_session_cap_s > 0.0 && this_dur > cfg.sticky_session_cap_s) {
                this_dur = cfg.sticky_session_cap_s;
            }
            cfg.duration_s = this_dur;
            cfg.session_index = sidx;
            cfg.last_span_ms = 0;
            cfg.last_game_id[0] = '\0';
            cfg.last_room_id[0] = '\0';
            cfg.last_end_reason[0] = '\0';
            cfg.last_server_error[0] = '\0';
            cfg.last_self_sid = -1;
            cfg.last_peer_count = 0;
            cfg.last_shard_records = 0;

            if (sidx > 1) {
                struct timespec ts = {1, 0};
                nanosleep(&ts, NULL);
                if (cfg.public_mode) {
                    refresh_public_tokens(&cfg);
                }
            }

            int rc = run_session(&cfg);
            if (rc == 3) {
                cfg.target_game_id[0] = '\0';
                cfg.sticky_fallback = 1;
                snprintf(cfg.sticky_fallback_reason, sizeof(cfg.sticky_fallback_reason),
                         "rejected_custom_lobby");
                continue;
            }
            if (!cfg.target_game_id[0] && cfg.last_game_id[0]) {
                snprintf(cfg.target_game_id, sizeof(cfg.target_game_id), "%s", cfg.last_game_id);
            }
            if (cfg.last_span_ms > 0) {
                cfg.room_occupancy_ms += cfg.last_span_ms;
            }
            log_msg("sticky: session=%d rc=%d game_id=%s target=%s room=%s span_ms=%lld "
                    "total_occupancy_ms=%lld end_reason=%s server_error='%s' self_sid=%d "
                    "peers=%d records=%llu fallback=%d",
                    sidx, rc, cfg.last_game_id, cfg.target_game_id, cfg.last_room_id,
                    cfg.last_span_ms, cfg.room_occupancy_ms, cfg.last_end_reason,
                    cfg.last_server_error, cfg.last_self_sid, cfg.last_peer_count,
                    (unsigned long long)cfg.last_shard_records, cfg.sticky_fallback);

            if (cfg.room_occupancy_ms >= target_ms) {
                break;
            }
        }
        printf("sticky_summary_target_game_id=%s\n", cfg.target_game_id);
        printf("sticky_summary_sessions=%d\n", cfg.session_index);
        printf("sticky_summary_room_occupancy_ms=%lld\n", cfg.room_occupancy_ms);
        printf("sticky_summary_fallback=%d\n", cfg.sticky_fallback);
        printf("sticky_summary_fallback_reason=%s\n", cfg.sticky_fallback_reason);
        return (cfg.room_occupancy_ms + 1000 >= target_ms) ? 0 : 1;
    }

    /* WARP pool re-pick on failure.
     *
     * The selection rule is: pick one healthy member uniformly at random once
     * per bot process and keep it sticky for the bot's life; if the chosen
     * member FAILS, re-pick another healthy member and log the switch; if
     * every member in the pool fails, fall back to the sanctioned single
     * entrypoint http://127.0.0.1:51680.
     *
     * run_session() returns 0 on a clean session and non-zero when the
     * session could not be established or was cut off, which is exactly the
     * signal that the egress member is unusable for this bot. */
    if (cfg.warp_pool_enabled) {
        /* The exclusion list holds the EGRESS IPs that already failed, not
         * the tunnel ports: the matchmaker rate limits by egress IP, so a
         * failed IP must not be handed out again even if another tunnel
         * shares it. */
        char tried[32][64];
        size_t n_tried = 0;
        char cur_url[256];
        snprintf(cur_url, sizeof(cur_url), "%s", cfg.selected_proxy);

        for (int attempt = 0; attempt < 8; attempt++) {
            int rc = run_session(&cfg);
            if (rc == 0) return 0;

            /* The egress IP failed. Remember it and pick another one.
             *
             * A captcha-gated egress is the strongest possible reason to
             * move on: the matchmaker answers 400 CaptchaRequired for that
             * IP, so retrying it can never succeed. It is recorded as failed
             * exactly like any other broken member. */
            if (n_tried < 32 && cfg.selected_egress[0]) {
                snprintf(tried[n_tried], sizeof(tried[0]), "%s", cfg.selected_egress);
                n_tried++;
            }
            int was_captcha_gated = (rc == 4 || cfg.captcha_gated);
            if (was_captcha_gated) {
                int64_t wait_ms = backoff_with_jitter_ms(3, attempt, 30);
                log_msg("warp pool: egress %s captcha_gated/rate_limited (rc=%d, count=%d), "
                        "backing off %lldms and re-picking",
                        cfg.selected_egress, rc, cfg.captcha_gate_count, (long long)wait_ms);
                sleep_ms(wait_ms);
            } else {
                int64_t wait_ms = backoff_with_jitter_ms(2, attempt, 15);
                log_msg("warp pool: egress %s failed (rc=%d), backing off %lldms and re-picking",
                        cfg.selected_egress, rc, (long long)wait_ms);
                sleep_ms(wait_ms);
            }

            char nurl[256], neg[64];
            if (warp_pool_pick(cfg.warp_pool_path, nurl, sizeof(nurl), neg, sizeof(neg), tried,
                               n_tried) != 0) {
                /* All pool egresses have been tried in this cycle. Reset the
                 * exclusion list, rotate region, and keep the fleet alive with
                 * jittered backoff instead of stalling or dying on a gate. */
                if (was_captcha_gated) {
                    char prev[sizeof(cfg.region)];
                    snprintf(prev, sizeof(prev), "%s", cfg.region);
                    const char *next_region = rotate_region(cfg.region, sizeof(cfg.region));
                    int64_t wait_ms = backoff_with_jitter_ms(5, attempt, 30);
                    log_msg("warp pool: all egresses tried while captcha_gated, rotating region "
                            "%s -> %s, clearing tried list, backing off %lldms",
                            prev, next_region, (long long)wait_ms);
                    n_tried = 0;
                    sleep_ms(wait_ms);
                    continue;
                }
                log_msg("warp pool: every healthy egress failed, falling back to 127.0.0.1:51680");
                snprintf(cfg.proxy_url_buf, sizeof(cfg.proxy_url_buf), "http://127.0.0.1:51680");
                snprintf(cfg.selected_proxy, sizeof(cfg.selected_proxy), "%s",
                         "http://127.0.0.1:51680");
                cfg.proxy_url = cfg.proxy_url_buf;
                /* The residential fallback resolves the SAME lobby if the
                 * region is unchanged, so rotate the region before using
                 * it. */
                {
                    char prev[sizeof(cfg.region)];
                    snprintf(prev, sizeof(prev), "%s", cfg.region);
                    const char *next_region = rotate_region(cfg.region, sizeof(cfg.region));
                    log_msg("warp pool: residential fallback, rotating region %s -> %s",
                            prev, next_region);
                }
                {
                    int rc = run_session(&cfg);
                    if (rc == 0) return 0;
                    /* The fallback was cut too. Rotate and try the pool
                     * again, so the bot keeps making progress instead of
                     * giving up after one fallback. */
                    log_msg("warp pool: residential fallback also failed (rc=%d), rotating region "
                            "and retrying the pool", rc);
                    rotate_region(cfg.region, sizeof(cfg.region));
                    /* Clear the exclusion list so a healthy egress can be
                     * picked again on this retry. */
                    n_tried = 0;
                    /* The for-loop header advances attempt; stop here on the last iteration. */
                    if (attempt + 1 >= 8) {
                        log_msg("warp pool: exhausted all attempts, giving up");
                        return 1;
                    }
                    continue;
                }
            }
            snprintf(cfg.proxy_url_buf, sizeof(cfg.proxy_url_buf), "%s", nurl);
            snprintf(cfg.selected_proxy, sizeof(cfg.selected_proxy), "%s", nurl);
            snprintf(cfg.selected_egress, sizeof(cfg.selected_egress), "%s", neg);
            cfg.proxy_url = cfg.proxy_url_buf;
            snprintf(cur_url, sizeof(cur_url), "%s", nurl);
            log_msg("warp pool: switched to %s (egress %s)", nurl, neg);

            /* Rotate the region so the next seek-game resolves a DIFFERENT
             * lobby. The lobby is chosen by region, so without this the
             * re-picked egress lands in the same lobby and gets cut the
             * same way. */
            {
                char prev[sizeof(cfg.region)];
                snprintf(prev, sizeof(prev), "%s", cfg.region);
                const char *next_region = rotate_region(cfg.region, sizeof(cfg.region));
                if (strcmp(prev, next_region) != 0) {
                    log_msg("warp pool: rotating region %s -> %s to reach a different lobby",
                            prev, next_region);
                }
            }
        }
        return 1;
    }
    for (int retry = 0; retry < 6; retry++) {
        int rc = run_session(&cfg);
        if (rc == 0) return 0;
        if (rc == 3) {
            cfg.target_game_id[0] = '\0';
            cfg.sticky_fallback = 1;
            snprintf(cfg.sticky_fallback_reason, sizeof(cfg.sticky_fallback_reason),
                     "rejected_custom_lobby");
            if (cfg.public_mode) (void)refresh_public_tokens(&cfg);
            sleep_ms(backoff_with_jitter_ms(1, 0, 2));
            continue;
        }
        if (rc == 2 || rc == 4) {
            int64_t wait_ms = backoff_with_jitter_ms(rc == 4 ? 3 : 2, retry, 30);
            char prev[sizeof(cfg.region)];
            snprintf(prev, sizeof(prev), "%s", cfg.region);
            const char *next_region = cfg.region;
            if (!cfg.session_loaded) {
                next_region = rotate_region(cfg.region, sizeof(cfg.region));
            }
            log_msg("session retry %d/6 after rc=%d (end_reason=%s captcha_gated=%d "
                    "rate_limited=%d), region %s -> %s, backoff %lldms",
                    retry + 1, rc, cfg.last_end_reason, cfg.captcha_gated,
                    cfg.token_refresh_rate_limited, prev, next_region, (long long)wait_ms);
            sleep_ms(wait_ms);
            if (cfg.public_mode && rc == 4 && !cfg.token_refresh_rate_limited) {
                (void)refresh_public_tokens(&cfg);
            }
            continue;
        }
        return rc;
    }
    log_msg("session retries exhausted (last rc/end_reason=%s captcha_gated=%d)",
            cfg.last_end_reason, cfg.captcha_gated);
    return 1;
}
