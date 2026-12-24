/* Pure-C11 canonical KRBOT1 trainer (48 -> 128(ReLU) -> 64(ReLU) -> 14, 15,438 f32 params).
 * Reads KRDEMO1\0 binary rollout shards (248 B/frame: 48 f32 obs + 14 f32 act)
 * and writes bit-compatible KRBOT1\0\0 (61,776 B) weight files with zero Python/PyTorch deps.
 */
#define _POSIX_C_SOURCE 200809L
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#define OBS_DIM 48
#define H1_DIM  128
#define H2_DIM  64
#define ACT_DIM 14
#define FRAME_FLOATS (OBS_DIM + ACT_DIM)
#define FRAME_BYTES  (FRAME_FLOATS * 4)

#define W1_LEN (OBS_DIM * H1_DIM)
#define B1_LEN H1_DIM
#define W2_LEN (H1_DIM * H2_DIM)
#define B2_LEN H2_DIM
#define W3_LEN (H2_DIM * ACT_DIM)
#define B3_LEN ACT_DIM
#define TOTAL_PARAMS (W1_LEN + B1_LEN + W2_LEN + B2_LEN + W3_LEN + B3_LEN)

static const int CONT_IDXS[5] = {0, 1, 5, 6, 8};
static const int BIN_IDXS[4]  = {2, 3, 4, 7};
static const float BIN_POS_W[4] = {1.5f, 2.0f, 3.0f, 2.0f};

static uint64_t rng_state = 0x9E3779B97F4A7C15ULL;

static uint64_t xorshift64(void) {
    uint64_t x = rng_state;
    x ^= x >> 12;
    x ^= x << 25;
    x ^= x >> 27;
    rng_state = x;
    return x * 0x2545F4914F6CDD1DULL;
}

static float rand_uniform(float lo, float hi) {
    float u = (float)((xorshift64() >> 11) * (1.0 / 9007199254740992.0));
    return lo + (hi - lo) * u;
}

typedef struct {
    float w1[W1_LEN], b1[B1_LEN];
    float w2[W2_LEN], b2[B2_LEN];
    float w3[W3_LEN], b3[B3_LEN];
} Net;

static void net_init(Net *n) {
    float s1 = sqrtf(2.0f / (float)OBS_DIM);
    float s2 = sqrtf(2.0f / (float)H1_DIM);
    float s3 = sqrtf(2.0f / (float)H2_DIM);
    for (int i = 0; i < W1_LEN; i++) n->w1[i] = rand_uniform(-s1, s1);
    for (int i = 0; i < B1_LEN; i++) n->b1[i] = 0.0f;
    for (int i = 0; i < W2_LEN; i++) n->w2[i] = rand_uniform(-s2, s2);
    for (int i = 0; i < B2_LEN; i++) n->b2[i] = 0.0f;
    for (int i = 0; i < W3_LEN; i++) n->w3[i] = rand_uniform(-s3, s3);
    for (int i = 0; i < B3_LEN; i++) n->b3[i] = 0.0f;
}

static void adamw_step(float *p, const float *g, float *m, float *v, int len,
                       float lr, float beta1, float beta2, float eps, float wd,
                       float b1c, float b2c) {
    for (int i = 0; i < len; i++) {
        float gi = g[i];
        m[i] = beta1 * m[i] + (1.0f - beta1) * gi;
        v[i] = beta2 * v[i] + (1.0f - beta2) * gi * gi;
        float mh = m[i] / b1c;
        float vh = v[i] / b2c;
        p[i] = p[i] * (1.0f - lr * wd) - lr * mh / (sqrtf(vh) + eps);
    }
}

static float sigmoidf(float x) {
    if (x < -15.0f) return 0.0f;
    if (x > 15.0f) return 1.0f;
    return 1.0f / (1.0f + expf(-x));
}

static int save_krbot1(const char *path, const Net *n) {
    FILE *fp = fopen(path, "wb");
    if (!fp) {
        perror("fopen output");
        return -1;
    }
    const char magic[8] = {'K', 'R', 'B', 'O', 'T', '1', '\0', '\0'};
    uint32_t dims[4] = {OBS_DIM, H1_DIM, H2_DIM, ACT_DIM};
    if (fwrite(magic, 1, 8, fp) != 8 ||
        fwrite(dims, sizeof(uint32_t), 4, fp) != 4 ||
        fwrite(n->w1, sizeof(float), W1_LEN, fp) != W1_LEN ||
        fwrite(n->b1, sizeof(float), B1_LEN, fp) != B1_LEN ||
        fwrite(n->w2, sizeof(float), W2_LEN, fp) != W2_LEN ||
        fwrite(n->b2, sizeof(float), B2_LEN, fp) != B2_LEN ||
        fwrite(n->w3, sizeof(float), W3_LEN, fp) != W3_LEN ||
        fwrite(n->b3, sizeof(float), B3_LEN, fp) != B3_LEN) {
        fclose(fp);
        fprintf(stderr, "short write saving %s\n", path);
        return -1;
    }
    fclose(fp);
    return 0;
}

static float *load_krdemo(const char *path, size_t *out_frames) {
    FILE *fp = fopen(path, "rb");
    if (!fp) {
        perror("fopen krdemo");
        return NULL;
    }
    char magic[8];
    if (fread(magic, 1, 8, fp) != 8 || memcmp(magic, "KRDEMO1\0", 8) != 0) {
        fclose(fp);
        fprintf(stderr, "bad KRDEMO1 magic in %s\n", path);
        return NULL;
    }
    if (fseek(fp, 0, SEEK_END) != 0) {
        fclose(fp);
        return NULL;
    }
    long sz = ftell(fp);
    if (sz < 8) {
        fclose(fp);
        return NULL;
    }
    size_t body = (size_t)(sz - 8);
    size_t n = body / FRAME_BYTES;
    if (n == 0) {
        fclose(fp);
        fprintf(stderr, "no frames in %s\n", path);
        return NULL;
    }
    if (fseek(fp, 8, SEEK_SET) != 0) {
        fclose(fp);
        return NULL;
    }
    float *data = (float *)malloc(n * FRAME_FLOATS * sizeof(float));
    if (!data) {
        fclose(fp);
        return NULL;
    }
    if (fread(data, sizeof(float), n * FRAME_FLOATS, fp) != n * FRAME_FLOATS) {
        free(data);
        fclose(fp);
        return NULL;
    }
    fclose(fp);
    *out_frames = n;
    return data;
}

static double now_s(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

int main(int argc, char **argv) {
    const char *in_path = NULL;
    const char *out_path = NULL;
    int epochs = 6;
    int batch_size = 256;
    float lr = 1.5e-3f;
    uint64_t seed = 20261224ULL;

    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "--in") == 0 && i + 1 < argc) in_path = argv[++i];
        else if (strcmp(argv[i], "--out") == 0 && i + 1 < argc) out_path = argv[++i];
        else if (strcmp(argv[i], "--epochs") == 0 && i + 1 < argc) epochs = atoi(argv[++i]);
        else if (strcmp(argv[i], "--batch") == 0 && i + 1 < argc) batch_size = atoi(argv[++i]);
        else if (strcmp(argv[i], "--lr") == 0 && i + 1 < argc) lr = strtof(argv[++i], NULL);
        else if (strcmp(argv[i], "--seed") == 0 && i + 1 < argc) seed = strtoull(argv[++i], NULL, 10);
        else {
            fprintf(stderr, "usage: %s --in <round.krdemo> --out <weights.krbot> [--epochs N] [--batch N] [--lr F]\n", argv[0]);
            return 1;
        }
    }
    if (!in_path || !out_path || epochs <= 0 || batch_size <= 0) {
        fprintf(stderr, "missing required --in/--out arguments\n");
        return 1;
    }

    rng_state = seed ? seed : 1ULL;
    size_t n_frames = 0;
    float *data = load_krdemo(in_path, &n_frames);
    if (!data) return 1;

    Net *net = (Net *)calloc(1, sizeof(Net));
    Net *grad = (Net *)calloc(1, sizeof(Net));
    Net *m = (Net *)calloc(1, sizeof(Net));
    Net *v = (Net *)calloc(1, sizeof(Net));
    int *perm = (int *)malloc(n_frames * sizeof(int));
    if (!net || !grad || !m || !v || !perm) {
        fprintf(stderr, "OOM\n");
        return 1;
    }
    net_init(net);
    for (size_t i = 0; i < n_frames; i++) perm[i] = (int)i;

    double t0 = now_s();
    int step_idx = 0;
    for (int ep = 0; ep < epochs; ep++) {
        for (size_t i = n_frames - 1; i > 0; i--) {
            size_t j = (size_t)(xorshift64() % (i + 1));
            int tmp = perm[i]; perm[i] = perm[j]; perm[j] = tmp;
        }
        double ep_loss = 0.0;
        size_t batches = 0;
        for (size_t s = 0; s < n_frames; s += (size_t)batch_size) {
            size_t end = s + (size_t)batch_size;
            if (end > n_frames) end = n_frames;
            size_t bsz = end - s;
            float inv_b = 1.0f / (float)bsz;
            memset(grad, 0, sizeof(Net));
            double b_loss = 0.0;

            for (size_t bi = s; bi < end; bi++) {
                const float *frame = data + (size_t)perm[bi] * FRAME_FLOATS;
                const float *x = frame;
                const float *y = frame + OBS_DIM;
                float sw = (x[17] > 0.5f && x[25] > 0.5f) ? 2.5f : 1.0f;

                float h1[H1_DIM], h2[H2_DIM], out[ACT_DIM];
                for (int r = 0; r < H1_DIM; r++) {
                    float acc = net->b1[r];
                    const float *wr = net->w1 + r * OBS_DIM;
                    for (int c = 0; c < OBS_DIM; c++) acc += wr[c] * x[c];
                    h1[r] = acc > 0.0f ? acc : 0.0f;
                }
                for (int r = 0; r < H2_DIM; r++) {
                    float acc = net->b2[r];
                    const float *wr = net->w2 + r * H1_DIM;
                    for (int c = 0; c < H1_DIM; c++) acc += wr[c] * h1[c];
                    h2[r] = acc > 0.0f ? acc : 0.0f;
                }
                for (int r = 0; r < ACT_DIM; r++) {
                    float acc = net->b3[r];
                    const float *wr = net->w3 + r * H2_DIM;
                    for (int c = 0; c < H2_DIM; c++) acc += wr[c] * h2[c];
                    out[r] = acc;
                }

                float d_out[ACT_DIM] = {0};
                float s_loss = 0.0f;
                for (int k = 0; k < 5; k++) {
                    int idx = CONT_IDXS[k];
                    float pred = tanhf(out[idx]);
                    float diff = pred - y[idx];
                    float cw = (idx == 5 || idx == 6) ? (sw * (0.2f + 1.0f)) : (sw * 0.2f);
                    s_loss += cw * diff * diff;
                    d_out[idx] = cw * 2.0f * diff * (1.0f - pred * pred) * inv_b;
                }
                for (int k = 0; k < 4; k++) {
                    int idx = BIN_IDXS[k];
                    float p = sigmoidf(out[idx]);
                    float t = y[idx];
                    float pw = BIN_POS_W[k];
                    float bw = sw * 0.25f;
                    float wt = t > 0.5f ? pw : 1.0f;
                    float logp = out[idx] > 0.0f ? -log1pf(expf(-out[idx])) : (out[idx] - log1pf(expf(out[idx])));
                    float log1mp = out[idx] > 0.0f ? (-out[idx] - log1pf(expf(-out[idx]))) : -log1pf(expf(out[idx]));
                    s_loss += bw * -(t * pw * logp + (1.0f - t) * log1mp);
                    d_out[idx] = bw * (t > 0.5f ? (pw * (p - 1.0f)) : p) * inv_b;
                    (void)wt;
                }
                b_loss += (double)s_loss * (double)inv_b;

                float d_h2[H2_DIM] = {0};
                for (int r = 0; r < ACT_DIM; r++) {
                    float dr = d_out[r];
                    if (dr == 0.0f) continue;
                    grad->b3[r] += dr;
                    float *gw = grad->w3 + r * H2_DIM;
                    const float *wr = net->w3 + r * H2_DIM;
                    for (int c = 0; c < H2_DIM; c++) {
                        gw[c] += dr * h2[c];
                        d_h2[c] += dr * wr[c];
                    }
                }
                float d_h1[H1_DIM] = {0};
                for (int r = 0; r < H2_DIM; r++) {
                    if (h2[r] <= 0.0f) continue;
                    float dr = d_h2[r];
                    grad->b2[r] += dr;
                    float *gw = grad->w2 + r * H1_DIM;
                    const float *wr = net->w2 + r * H1_DIM;
                    for (int c = 0; c < H1_DIM; c++) {
                        gw[c] += dr * h1[c];
                        d_h1[c] += dr * wr[c];
                    }
                }
                for (int r = 0; r < H1_DIM; r++) {
                    if (h1[r] <= 0.0f) continue;
                    float dr = d_h1[r];
                    grad->b1[r] += dr;
                    float *gw = grad->w1 + r * OBS_DIM;
                    for (int c = 0; c < OBS_DIM; c++) gw[c] += dr * x[c];
                }
            }

            step_idx++;
            float b1c = 1.0f - powf(0.9f, (float)step_idx);
            float b2c = 1.0f - powf(0.999f, (float)step_idx);
            adamw_step(net->w1, grad->w1, m->w1, v->w1, W1_LEN, lr, 0.9f, 0.999f, 1e-8f, 1e-4f, b1c, b2c);
            adamw_step(net->b1, grad->b1, m->b1, v->b1, B1_LEN, lr, 0.9f, 0.999f, 1e-8f, 0.0f, b1c, b2c);
            adamw_step(net->w2, grad->w2, m->w2, v->w2, W2_LEN, lr, 0.9f, 0.999f, 1e-8f, 1e-4f, b1c, b2c);
            adamw_step(net->b2, grad->b2, m->b2, v->b2, B2_LEN, lr, 0.9f, 0.999f, 1e-8f, 0.0f, b1c, b2c);
            adamw_step(net->w3, grad->w3, m->w3, v->w3, W3_LEN, lr, 0.9f, 0.999f, 1e-8f, 1e-4f, b1c, b2c);
            adamw_step(net->b3, grad->b3, m->b3, v->b3, B3_LEN, lr, 0.9f, 0.999f, 1e-8f, 0.0f, b1c, b2c);
            ep_loss += b_loss;
            batches++;
        }
        printf("[epoch %d/%d] frames=%zu loss=%.5f\n", ep + 1, epochs, n_frames, ep_loss / (double)(batches ? batches : 1));
    }

    if (save_krbot1(out_path, net) != 0) return 1;
    printf("KRBOT1_OK out=%s params=%d bytes=%zu elapsed_s=%.2f\n",
           out_path, TOTAL_PARAMS, (size_t)(24 + TOTAL_PARAMS * 4), now_s() - t0);

    free(perm); free(v); free(m); free(grad); free(net); free(data);
    return 0;
}
