#ifndef KN_COMMON_H
#define KN_COMMON_H

#ifndef _POSIX_C_SOURCE
#define _POSIX_C_SOURCE 200809L
#endif

#include <ctype.h>
#include <errno.h>
#include <math.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

#define KN_OBS_DIM 48
#define KN_ACT_DIM 14
#define KN_FRAME_FLOATS (KN_OBS_DIM + KN_ACT_DIM)
#define KN_FRAME_BYTES (KN_FRAME_FLOATS * 4)

#define KN_HIDDEN_1 128
#define KN_HIDDEN_2 64
#define KN_KRBOT1_PARAMS ((KN_OBS_DIM * KN_HIDDEN_1 + KN_HIDDEN_1) + \
                          (KN_HIDDEN_1 * KN_HIDDEN_2 + KN_HIDDEN_2) + \
                          (KN_HIDDEN_2 * KN_ACT_DIM + KN_ACT_DIM)) /* 15438 */
#define KN_KRBOT1_HEADER_BYTES 24
#define KN_KRBOT1_FILE_BYTES (KN_KRBOT1_HEADER_BYTES + KN_KRBOT1_PARAMS * 4) /* 61776 */

#define KN_STRAFE_PHASE_RATE 2.8
#define KN_PI 3.14159265358979323846

static inline void kn_now_utc(char out[32]) {
    time_t t = time(NULL);
    struct tm tm_utc;
    gmtime_r(&t, &tm_utc);
    strftime(out, 32, "%Y-%m-%dT%H:%M:%SZ", &tm_utc);
}

static inline uint64_t kn_fnv1a64(const char *s, size_t len) {
    uint64_t h = 14695981039346656037ULL;
    for (size_t i = 0; i < len; i++) {
        h ^= (uint8_t)s[i];
        h *= 1099511628211ULL;
    }
    return h;
}

/* ==================== Pure C11 SHA-256 ==================== */

typedef struct {
    uint32_t state[8];
    uint64_t bitlen;
    uint8_t data[64];
    size_t datalen;
} kn_sha256_ctx;

static inline uint32_t kn_rotr32(uint32_t x, uint32_t n) {
    return (x >> n) | (x << (32 - n));
}

static inline void kn_sha256_transform(kn_sha256_ctx *ctx, const uint8_t data[64]) {
    static const uint32_t k[64] = {
        0x428a2f98u,0x71374491u,0xb5c0fbcfu,0xe9b5dba5u,0x3956c25bu,0x59f111f1u,0x923f82a4u,0xab1c5ed5u,
        0xd807aa98u,0x12835b01u,0x243185beu,0x550c7dc3u,0x72be5d74u,0x80deb1feu,0x9bdc06a7u,0xc19bf174u,
        0xe49b69c1u,0xefbe4786u,0x0fc19dc6u,0x240ca1ccu,0x2de92c6fu,0x4a7484aau,0x5cb0a9dcu,0x76f988dau,
        0x983e5152u,0xa831c66du,0xb00327c8u,0xbf597fc7u,0xc6e00bf3u,0xd5a79147u,0x06ca6351u,0x14292967u,
        0x27b70a85u,0x2e1b2138u,0x4d2c6dfcu,0x53380d13u,0x650a7354u,0x766a0abbu,0x81c2c92eu,0x92722c85u,
        0xa2bfe8a1u,0xa81a664bu,0xc24b8b70u,0xc76c51a3u,0xd192e819u,0xd6990624u,0xf40e3585u,0x106aa070u,
        0x19a4c116u,0x1e376c08u,0x2748774cu,0x34b0bcb5u,0x391c0cb3u,0x4ed8aa4au,0x5b9cca4fu,0x682e6ff3u,
        0x748f82eeu,0x78a5636fu,0x84c87814u,0x8cc70208u,0x90befffau,0xa4506cebu,0xbef9a3f7u,0xc67178f2u
    };
    uint32_t m[64];
    for (int i = 0, j = 0; i < 16; ++i, j += 4) {
        m[i] = ((uint32_t)data[j] << 24) | ((uint32_t)data[j + 1] << 16) |
               ((uint32_t)data[j + 2] << 8) | ((uint32_t)data[j + 3]);
    }
    for (int i = 16; i < 64; ++i) {
        uint32_t s0 = kn_rotr32(m[i - 15], 7) ^ kn_rotr32(m[i - 15], 18) ^ (m[i - 15] >> 3);
        uint32_t s1 = kn_rotr32(m[i - 2], 17) ^ kn_rotr32(m[i - 2], 19) ^ (m[i - 2] >> 10);
        m[i] = m[i - 16] + s0 + m[i - 7] + s1;
    }
    uint32_t a = ctx->state[0], b = ctx->state[1], c = ctx->state[2], d = ctx->state[3];
    uint32_t e = ctx->state[4], f = ctx->state[5], g = ctx->state[6], h = ctx->state[7];
    for (int i = 0; i < 64; ++i) {
        uint32_t S1 = kn_rotr32(e, 6) ^ kn_rotr32(e, 11) ^ kn_rotr32(e, 25);
        uint32_t ch = (e & f) ^ ((~e) & g);
        uint32_t temp1 = h + S1 + ch + k[i] + m[i];
        uint32_t S0 = kn_rotr32(a, 2) ^ kn_rotr32(a, 13) ^ kn_rotr32(a, 22);
        uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
        uint32_t temp2 = S0 + maj;
        h = g; g = f; f = e; e = d + temp1;
        d = c; c = b; b = a; a = temp1 + temp2;
    }
    ctx->state[0] += a; ctx->state[1] += b; ctx->state[2] += c; ctx->state[3] += d;
    ctx->state[4] += e; ctx->state[5] += f; ctx->state[6] += g; ctx->state[7] += h;
}

static inline void kn_sha256_init(kn_sha256_ctx *ctx) {
    ctx->datalen = 0;
    ctx->bitlen = 0;
    ctx->state[0] = 0x6a09e667u; ctx->state[1] = 0xbb67ae85u;
    ctx->state[2] = 0x3c6ef372u; ctx->state[3] = 0xa54ff53au;
    ctx->state[4] = 0x510e527fu; ctx->state[5] = 0x9b05688cu;
    ctx->state[6] = 0x1f83d9abu; ctx->state[7] = 0x5be0cd19u;
}

static inline void kn_sha256_update(kn_sha256_ctx *ctx, const uint8_t *data, size_t len) {
    for (size_t i = 0; i < len; ++i) {
        ctx->data[ctx->datalen++] = data[i];
        if (ctx->datalen == 64) {
            kn_sha256_transform(ctx, ctx->data);
            ctx->bitlen += 512;
            ctx->datalen = 0;
        }
    }
}

static inline void kn_sha256_final(kn_sha256_ctx *ctx, uint8_t hash[32]) {
    size_t i = ctx->datalen;
    if (ctx->datalen < 56) {
        ctx->data[i++] = 0x80;
        while (i < 56) ctx->data[i++] = 0x00;
    } else {
        ctx->data[i++] = 0x80;
        while (i < 64) ctx->data[i++] = 0x00;
        kn_sha256_transform(ctx, ctx->data);
        memset(ctx->data, 0, 56);
    }
    ctx->bitlen += ctx->datalen * 8ULL;
    for (int j = 0; j < 8; ++j) {
        ctx->data[63 - j] = (uint8_t)((ctx->bitlen >> (j * 8)) & 0xffu);
    }
    kn_sha256_transform(ctx, ctx->data);
    for (int j = 0; j < 8; ++j) {
        hash[j * 4 + 0] = (uint8_t)((ctx->state[j] >> 24) & 0xffu);
        hash[j * 4 + 1] = (uint8_t)((ctx->state[j] >> 16) & 0xffu);
        hash[j * 4 + 2] = (uint8_t)((ctx->state[j] >> 8) & 0xffu);
        hash[j * 4 + 3] = (uint8_t)(ctx->state[j] & 0xffu);
    }
}

static inline void kn_sha256_to_hex(const uint8_t hash[32], char hex[65]) {
    static const char lut[] = "0123456789abcdef";
    for (int i = 0; i < 32; ++i) {
        hex[i * 2]     = lut[(hash[i] >> 4) & 0xF];
        hex[i * 2 + 1] = lut[hash[i] & 0xF];
    }
    hex[64] = '\0';
}

static inline bool kn_sha256_file(const char *path, char hex_out[65]) {
    FILE *fp = fopen(path, "rb");
    if (!fp) return false;
    kn_sha256_ctx ctx;
    kn_sha256_init(&ctx);
    uint8_t buf[65536];
    size_t n;
    while ((n = fread(buf, 1, sizeof(buf), fp)) > 0) {
        kn_sha256_update(&ctx, buf, n);
    }
    bool ok = !ferror(fp);
    fclose(fp);
    if (!ok) return false;
    uint8_t hash[32];
    kn_sha256_final(&ctx, hash);
    kn_sha256_to_hex(hash, hex_out);
    return true;
}

static inline void kn_sha256_bytes(const void *data, size_t len, char hex_out[65]) {
    kn_sha256_ctx ctx;
    kn_sha256_init(&ctx);
    kn_sha256_update(&ctx, (const uint8_t *)data, len);
    uint8_t hash[32];
    kn_sha256_final(&ctx, hash);
    kn_sha256_to_hex(hash, hex_out);
}

/* ==================== Canonical Feature Builder (48-dim f32) ==================== */

static inline double kn_wrap_pi(double angle) {
    /* Match Python ((angle + math.pi) % (2.0 * math.pi)) - math.pi exactly */
    double two_pi = 2.0 * KN_PI;
    double r = fmod(angle + KN_PI, two_pi);
    if (r < 0.0) r += two_pi;
    return r - KN_PI;
}

static inline float kn_clamp_finite_f32(float xf, float lo, float hi) {
    if (!isfinite(xf)) return 0.0f;
    if (xf < lo) return lo;
    if (xf > hi) return hi;
    return xf;
}

static inline float kn_sinf32(float xf) {
    if (!isfinite(xf)) return 0.0f;
    return sinf(xf);
}

static inline float kn_cosf32(float xf) {
    if (!isfinite(xf)) return 1.0f;
    return cosf(xf);
}

static inline void kn_axes_from_input_mask(int mask, float *mz, float *mx) {
    *mz = ((mask & 0x0001) ? 1.0f : 0.0f) - ((mask & 0x0002) ? 1.0f : 0.0f);
    *mx = ((mask & 0x0008) ? 1.0f : 0.0f) - ((mask & 0x0004) ? 1.0f : 0.0f);
}

typedef struct {
    double self_pos[3];
    double self_vel[3];
    double self_speed;
    bool has_self_speed;
    bool on_ground;
    bool crouching;
    double slide_timer;
    bool can_slide;
    double ammo_ratio;
    double hp_ratio;
    bool reload_active;
    double yaw;
    double pitch;
    bool has_enemy;
    double enemy_rel_pos[3];
    double enemy_rel_vel[3];
    double enemy_dist;
    bool enemy_los;
    double enemy_yaw_err;
    double enemy_pitch_err;
    double enemy_hp_ratio;
    double rays_8[8];
    double weapon_class;
    double weapon_range;
    double bhop_chain;
    double arc_clearance;
    double threat_yaw_err;
    double goal_dist;
    double goal_yaw_err;
    double next_turn_angle;
    double stuck_ratio;
    double behavior_code;
    double air_time;
    double strafe_phase;
} kn_feature_input;

static inline void kn_build_feature_vector(const kn_feature_input *in, float o[KN_OBS_DIM]) {
    const float POS_SCALE = 100.0f;
    const float VEL_SCALE = 100.0f;
    const float SPEED_SCALE = 120.0f;
    const float SLIDE_TIMER_SCALE = 0.35f;
    const float PITCH_SCALE = (float)(KN_PI / 2.0);
    const float ENEMY_REL_POS_SCALE = 100.0f;
    const float ENEMY_REL_VEL_SCALE = 50.0f;
    const float ENEMY_DIST_SCALE = 100.0f;
    const float ENEMY_YAW_ERR_SCALE = (float)KN_PI;
    const float ENEMY_PITCH_ERR_SCALE = (float)(KN_PI / 2.0);
    const float WEAPON_CLASS_SCALE = 15.0f;
    const float WEAPON_RANGE_SCALE = 200.0f;
    const float BHOP_CHAIN_SCALE = 10.0f;
    const float THREAT_YAW_ERR_SCALE = (float)KN_PI;
    const float GOAL_DIST_SCALE = 100.0f;
    const float GOAL_YAW_ERR_SCALE = (float)KN_PI;
    const float NEXT_TURN_WEIGHT = 0.25f;
    const float AIR_TIME_SCALE = 2.0f;

    double spd = in->has_self_speed ? in->self_speed : hypot(in->self_vel[0], in->self_vel[2]);
    o[0]  = kn_clamp_finite_f32((float)in->self_pos[0] / POS_SCALE, -5.0f, 5.0f);
    o[1]  = kn_clamp_finite_f32((float)in->self_pos[1] / POS_SCALE, -5.0f, 5.0f);
    o[2]  = kn_clamp_finite_f32((float)in->self_pos[2] / POS_SCALE, -5.0f, 5.0f);
    o[3]  = kn_clamp_finite_f32((float)in->self_vel[0] / VEL_SCALE, -3.0f, 3.0f);
    o[4]  = kn_clamp_finite_f32((float)in->self_vel[1] / VEL_SCALE, -3.0f, 3.0f);
    o[5]  = kn_clamp_finite_f32((float)in->self_vel[2] / VEL_SCALE, -3.0f, 3.0f);
    o[6]  = kn_clamp_finite_f32((float)spd / SPEED_SCALE, 0.0f, 3.0f);
    o[7]  = in->on_ground ? 1.0f : 0.0f;
    o[8]  = in->crouching ? 1.0f : 0.0f;
    o[9]  = kn_clamp_finite_f32((float)in->slide_timer / SLIDE_TIMER_SCALE, 0.0f, 1.0f);
    o[10] = in->can_slide ? 1.0f : 0.0f;
    o[11] = kn_clamp_finite_f32((float)in->ammo_ratio, 0.0f, 1.0f);
    o[12] = kn_clamp_finite_f32((float)in->hp_ratio, 0.0f, 1.0f);
    o[13] = in->reload_active ? 1.0f : 0.0f;
    o[14] = kn_sinf32((float)in->yaw);
    o[15] = kn_cosf32((float)in->yaw);
    o[16] = kn_clamp_finite_f32((float)in->pitch / PITCH_SCALE, -1.0f, 1.0f);
    o[17] = in->has_enemy ? 1.0f : 0.0f;
    o[18] = kn_clamp_finite_f32((float)in->enemy_rel_pos[0] / ENEMY_REL_POS_SCALE, -3.0f, 3.0f);
    o[19] = kn_clamp_finite_f32((float)in->enemy_rel_pos[1] / ENEMY_REL_POS_SCALE, -3.0f, 3.0f);
    o[20] = kn_clamp_finite_f32((float)in->enemy_rel_pos[2] / ENEMY_REL_POS_SCALE, -3.0f, 3.0f);
    o[21] = kn_clamp_finite_f32((float)in->enemy_rel_vel[0] / ENEMY_REL_VEL_SCALE, -3.0f, 3.0f);
    o[22] = kn_clamp_finite_f32((float)in->enemy_rel_vel[1] / ENEMY_REL_VEL_SCALE, -3.0f, 3.0f);
    o[23] = kn_clamp_finite_f32((float)in->enemy_rel_vel[2] / ENEMY_REL_VEL_SCALE, -3.0f, 3.0f);
    o[24] = kn_clamp_finite_f32((float)in->enemy_dist / ENEMY_DIST_SCALE, 0.0f, 3.0f);
    o[25] = in->enemy_los ? 1.0f : 0.0f;
    o[26] = kn_clamp_finite_f32((float)in->enemy_yaw_err / ENEMY_YAW_ERR_SCALE, -1.0f, 1.0f);
    o[27] = kn_clamp_finite_f32((float)in->enemy_pitch_err / ENEMY_PITCH_ERR_SCALE, -1.0f, 1.0f);
    o[28] = kn_clamp_finite_f32((float)in->enemy_hp_ratio, 0.0f, 1.0f);
    for (int i = 0; i < 8; ++i) {
        o[29 + i] = kn_clamp_finite_f32((float)in->rays_8[i], 0.0f, 1.0f);
    }
    o[37] = kn_clamp_finite_f32((float)in->weapon_class / WEAPON_CLASS_SCALE, 0.0f, 1.0f);
    o[38] = kn_clamp_finite_f32((float)in->weapon_range / WEAPON_RANGE_SCALE, 0.0f, 2.0f);
    o[39] = kn_clamp_finite_f32((float)in->bhop_chain / BHOP_CHAIN_SCALE, 0.0f, 2.0f);
    o[40] = kn_clamp_finite_f32((float)in->arc_clearance, 0.0f, 1.0f);
    o[41] = kn_clamp_finite_f32((float)in->threat_yaw_err / THREAT_YAW_ERR_SCALE, -1.0f, 1.0f);
    o[42] = kn_clamp_finite_f32((float)in->goal_dist / GOAL_DIST_SCALE, 0.0f, 3.0f);
    o[43] = kn_clamp_finite_f32(((float)in->goal_yaw_err + (float)in->next_turn_angle * NEXT_TURN_WEIGHT) / GOAL_YAW_ERR_SCALE, -1.0f, 1.0f);
    o[44] = kn_clamp_finite_f32((float)in->stuck_ratio, 0.0f, 1.0f);
    o[45] = kn_clamp_finite_f32((float)in->behavior_code, 0.0f, 1.0f);
    o[46] = kn_clamp_finite_f32((float)in->air_time / AIR_TIME_SCALE, 0.0f, 1.0f);
    o[47] = kn_sinf32((float)in->strafe_phase);
}

/* ==================== KRBOT1 Weights & Forward Pass ==================== */

typedef struct {
    uint8_t header[KN_KRBOT1_HEADER_BYTES];
    float params[KN_KRBOT1_PARAMS];
    char sha256[65];
} kn_krbot1;

static inline bool kn_krbot1_load(const char *path, kn_krbot1 *out) {
    FILE *fp = fopen(path, "rb");
    if (!fp) return false;
    uint8_t raw[KN_KRBOT1_FILE_BYTES];
    size_t n = fread(raw, 1, sizeof(raw), fp);
    int extra = fgetc(fp);
    fclose(fp);
    if (n != KN_KRBOT1_FILE_BYTES || extra != EOF) return false;
    if (memcmp(raw, "KRBOT1\0\0", 8) != 0) return false;
    uint32_t h_obs = 0, h_h1 = 0, h_h2 = 0, h_act = 0;
    memcpy(&h_obs, raw + 8, 4);
    memcpy(&h_h1, raw + 12, 4);
    memcpy(&h_h2, raw + 16, 4);
    memcpy(&h_act, raw + 20, 4);
    if (h_obs != KN_OBS_DIM || h_h1 != KN_HIDDEN_1 ||
        h_h2 != KN_HIDDEN_2 || h_act != KN_ACT_DIM) {
        return false;
    }
    memcpy(out->header, raw, KN_KRBOT1_HEADER_BYTES);
    memcpy(out->params, raw + KN_KRBOT1_HEADER_BYTES, KN_KRBOT1_PARAMS * sizeof(float));
    for (int i = 0; i < KN_KRBOT1_PARAMS; ++i) {
        if (!isfinite(out->params[i]) || fabsf(out->params[i]) > 100.0f) return false;
    }
    kn_sha256_bytes(raw, sizeof(raw), out->sha256);
    return true;
}

static inline bool kn_krbot1_save(const char *path, const kn_krbot1 *m, char sha_out[65]) {
    char tmp[1024];
    snprintf(tmp, sizeof(tmp), "%s.tmp.%d", path, (int)getpid());
    FILE *fp = fopen(tmp, "wb");
    if (!fp) return false;
    uint8_t raw[KN_KRBOT1_FILE_BYTES];
    memcpy(raw, m->header, KN_KRBOT1_HEADER_BYTES);
    memcpy(raw + KN_KRBOT1_HEADER_BYTES, m->params, KN_KRBOT1_PARAMS * sizeof(float));
    bool ok = (fwrite(raw, 1, sizeof(raw), fp) == sizeof(raw)) && (fflush(fp) == 0);
    fclose(fp);
    if (!ok) {
        unlink(tmp);
        return false;
    }
    if (rename(tmp, path) != 0) {
        unlink(tmp);
        return false;
    }
    if (sha_out) kn_sha256_bytes(raw, sizeof(raw), sha_out);
    return true;
}

static inline void kn_krbot1_forward(const kn_krbot1 *m, const float obs[KN_OBS_DIM], float act[KN_ACT_DIM]) {
    const float *w1 = m->params;
    const float *b1 = w1 + KN_HIDDEN_1 * KN_OBS_DIM;
    const float *w2 = b1 + KN_HIDDEN_1;
    const float *b2 = w2 + KN_HIDDEN_2 * KN_HIDDEN_1;
    const float *w3 = b2 + KN_HIDDEN_2;
    const float *b3 = w3 + KN_ACT_DIM * KN_HIDDEN_2;

    float h1[KN_HIDDEN_1];
    for (int i = 0; i < KN_HIDDEN_1; ++i) {
        float acc = b1[i];
        const float *row = w1 + i * KN_OBS_DIM;
        for (int j = 0; j < KN_OBS_DIM; ++j) acc += row[j] * obs[j];
        h1[i] = acc > 0.0f ? acc : 0.0f;
    }
    float h2[KN_HIDDEN_2];
    for (int i = 0; i < KN_HIDDEN_2; ++i) {
        float acc = b2[i];
        const float *row = w2 + i * KN_HIDDEN_1;
        for (int j = 0; j < KN_HIDDEN_1; ++j) acc += row[j] * h1[j];
        h2[i] = acc > 0.0f ? acc : 0.0f;
    }
    for (int i = 0; i < KN_ACT_DIM; ++i) {
        float acc = b3[i];
        const float *row = w3 + i * KN_HIDDEN_2;
        for (int j = 0; j < KN_HIDDEN_2; ++j) acc += row[j] * h2[j];
        act[i] = acc;
    }
}

/* ==================== Fast Lightweight JSON Helpers ==================== */

static inline const char *kn_json_find_key(const char *json, const char *key) {
    char pat[128];
    int n = snprintf(pat, sizeof(pat), "\"%s\":", key);
    if (n <= 0 || (size_t)n >= sizeof(pat)) return NULL;
    const char *p = strstr(json, pat);
    if (!p) return NULL;
    p += n;
    while (*p == ' ' || *p == '\t') p++;
    return p;
}

static inline bool kn_json_get_str(const char *json, const char *key, char *out, size_t out_sz) {
    const char *p = kn_json_find_key(json, key);
    if (!p || *p != '"') return false;
    p++;
    size_t i = 0;
    while (*p && *p != '"') {
        if (*p == '\\' && p[1]) {
            p++;
        }
        if (i + 1 < out_sz) out[i++] = *p;
        p++;
    }
    out[i] = '\0';
    return *p == '"';
}

static inline bool kn_json_get_double(const char *json, const char *key, double *out) {
    const char *p = kn_json_find_key(json, key);
    if (!p) return false;
    if (strncmp(p, "null", 4) == 0) return false;
    if (strncmp(p, "true", 4) == 0) { *out = 1.0; return true; }
    if (strncmp(p, "false", 5) == 0) { *out = 0.0; return true; }
    char *end = NULL;
    double v = strtod(p, &end);
    if (end == p || !isfinite(v)) return false;
    *out = v;
    return true;
}

static inline bool kn_json_get_int(const char *json, const char *key, int64_t *out) {
    const char *p = kn_json_find_key(json, key);
    if (!p) return false;
    if (strncmp(p, "null", 4) == 0) return false;
    if (strncmp(p, "true", 4) == 0) { *out = 1; return true; }
    if (strncmp(p, "false", 5) == 0) { *out = 0; return true; }
    char *end = NULL;
    long long v = strtoll(p, &end, 10);
    if (end == p) return false;
    *out = (int64_t)v;
    return true;
}

static inline bool kn_json_get_bool(const char *json, const char *key, bool *out) {
    const char *p = kn_json_find_key(json, key);
    if (!p) return false;
    if (strncmp(p, "true", 4) == 0) { *out = true; return true; }
    if (strncmp(p, "false", 5) == 0) { *out = false; return true; }
    if (*p == '1') { *out = true; return true; }
    if (*p == '0') { *out = false; return true; }
    return false;
}

static inline bool kn_json_get_double_array(const char *json, const char *key, double *out, int count) {
    const char *p = kn_json_find_key(json, key);
    if (!p || *p != '[') return false;
    p++;
    for (int i = 0; i < count; ++i) {
        while (*p == ' ' || *p == '\t' || *p == ',') p++;
        char *end = NULL;
        double v = strtod(p, &end);
        if (end == p || !isfinite(v)) return false;
        out[i] = v;
        p = end;
    }
    return true;
}

#endif /* KN_COMMON_H */
