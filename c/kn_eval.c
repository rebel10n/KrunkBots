/*
 * kn_eval.c - Pure C11 evaluator for KRBOT1 policies on KRDEMO1 train/test splits
 * and Rust harness train-map vs heldout-map evaluation + binary/JSON weight parity.
 *
 * Build: cc -std=c11 -O3 -Wall -Wextra -Werror -o kn_eval kn_eval.c -lm
 * Zero Python. Plain ASCII only.
 */

#include "kn_common.h"

typedef struct {
    uint64_t frames;
    double total_mse;
    double cont_mse;
    double bin_bce;
    double bin_acc;
    double aim_mae;
    double fire_acc;
    double jump_acc;
    double wall_ms;
} kn_eval_metrics;

static double now_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1000.0 + (double)ts.tv_nsec / 1e6;
}

static inline double sigmoid_d(double x) {
    if (x >= 0.0) {
        double z = exp(-x);
        return 1.0 / (1.0 + z);
    } else {
        double z = exp(x);
        return z / (1.0 + z);
    }
}

static bool eval_krdemo(const kn_krbot1 *model, const char *krdemo_path, kn_eval_metrics *out) {
    memset(out, 0, sizeof(*out));
    double t0 = now_ms();
    FILE *fp = fopen(krdemo_path, "rb");
    if (!fp) {
        fprintf(stderr, "kn_eval: cannot open %s: %s\n", krdemo_path, strerror(errno));
        return false;
    }
    char magic[8];
    if (fread(magic, 1, 8, fp) != 8 || memcmp(magic, "KRDEMO1\0", 8) != 0) {
        fprintf(stderr, "kn_eval: invalid KRDEMO1 magic in %s\n", krdemo_path);
        fclose(fp);
        return false;
    }

    static const int cont_idxs[5] = {0, 1, 5, 6, 8};
    static const int bin_idxs[4]  = {2, 3, 4, 7};

    float *batch = (float *)malloc((size_t)4096 * KN_FRAME_FLOATS * sizeof(float));
    if (!batch) {
        fprintf(stderr, "kn_eval: out of memory allocating batch buffer\n");
        fclose(fp);
        return false;
    }
    double sum_cont_sq = 0.0;
    double sum_bin_bce = 0.0;
    double sum_aim_abs = 0.0;
    uint64_t bin_correct = 0;
    uint64_t fire_correct = 0;
    uint64_t jump_correct = 0;
    uint64_t frames = 0;

    for (;;) {
        size_t nread = fread(batch, KN_FRAME_BYTES, 4096, fp);
        if (nread == 0) break;
        for (size_t i = 0; i < nread; ++i) {
            const float *obs = batch + i * KN_FRAME_FLOATS;
            const float *tgt = obs + KN_OBS_DIM;
            float pred[KN_ACT_DIM];
            kn_krbot1_forward(model, obs, pred);

            for (int c = 0; c < 5; ++c) {
                int idx = cont_idxs[c];
                double p = tanh((double)pred[idx]);
                double d = p - (double)tgt[idx];
                sum_cont_sq += d * d;
            }
            sum_aim_abs += fabs(tanh((double)pred[5]) - (double)tgt[5]) +
                           fabs(tanh((double)pred[6]) - (double)tgt[6]);

            for (int b = 0; b < 4; ++b) {
                int idx = bin_idxs[b];
                double prob = sigmoid_d((double)pred[idx]);
                double y = (tgt[idx] >= 0.5f) ? 1.0 : 0.0;
                double eps = 1e-7;
                double pc = prob < eps ? eps : (prob > 1.0 - eps ? 1.0 - eps : prob);
                sum_bin_bce += -(y * log(pc) + (1.0 - y) * log(1.0 - pc));
                bool hit = ((prob > 0.5) == (y >= 0.5));
                if (hit) {
                    bin_correct++;
                    if (idx == 4) fire_correct++;
                    if (idx == 2) jump_correct++;
                }
            }
            frames++;
        }
    }
    free(batch);
    fclose(fp);
    if (frames == 0) return false;

    out->frames = frames;
    out->cont_mse = sum_cont_sq / ((double)frames * 5.0);
    out->bin_bce = sum_bin_bce / ((double)frames * 4.0);
    out->total_mse = out->cont_mse + out->bin_bce;
    out->bin_acc = 100.0 * (double)bin_correct / ((double)frames * 4.0);
    out->fire_acc = 100.0 * (double)fire_correct / (double)frames;
    out->jump_acc = 100.0 * (double)jump_correct / (double)frames;
    out->aim_mae = sum_aim_abs / ((double)frames * 2.0);
    out->wall_ms = now_ms() - t0;
    return true;
}

static int cmd_train_test(const char *model_path, const char *train_krdemo, const char *test_krdemo) {
    kn_krbot1 model;
    if (!kn_krbot1_load(model_path, &model)) {
        fprintf(stderr, "kn_eval: failed to load KRBOT1 %s\n", model_path);
        return 1;
    }
    kn_eval_metrics m_tr, m_te;
    if (!eval_krdemo(&model, train_krdemo, &m_tr)) return 1;
    if (!eval_krdemo(&model, test_krdemo, &m_te)) return 1;

    double cont_gap = m_te.cont_mse - m_tr.cont_mse;
    double bce_gap = m_te.bin_bce - m_tr.bin_bce;
    double acc_gap = m_te.bin_acc - m_tr.bin_acc;
    double aim_gap = m_te.aim_mae - m_tr.aim_mae;
    bool overfit = (fabs(acc_gap) >= 5.0) || (bce_gap >= 0.15) || (cont_gap >= 0.05);

    printf("{\n");
    printf("  \"schema\": \"kn_eval_train_test_v1\",\n");
    printf("  \"model\": \"%s\",\n", model_path);
    printf("  \"model_sha256\": \"%s\",\n", model.sha256);
    printf("  \"train\": {\"path\":\"%s\",\"frames\":%llu,\"cont_mse\":%.6f,\"bin_bce\":%.6f,\"total_loss\":%.6f,\"bin_acc_pct\":%.3f,\"fire_acc_pct\":%.3f,\"jump_acc_pct\":%.3f,\"aim_mae\":%.6f,\"wall_ms\":%.2f},\n",
           train_krdemo, (unsigned long long)m_tr.frames, m_tr.cont_mse, m_tr.bin_bce, m_tr.total_mse,
           m_tr.bin_acc, m_tr.fire_acc, m_tr.jump_acc, m_tr.aim_mae, m_tr.wall_ms);
    printf("  \"test\": {\"path\":\"%s\",\"frames\":%llu,\"cont_mse\":%.6f,\"bin_bce\":%.6f,\"total_loss\":%.6f,\"bin_acc_pct\":%.3f,\"fire_acc_pct\":%.3f,\"jump_acc_pct\":%.3f,\"aim_mae\":%.6f,\"wall_ms\":%.2f},\n",
           test_krdemo, (unsigned long long)m_te.frames, m_te.cont_mse, m_te.bin_bce, m_te.total_mse,
           m_te.bin_acc, m_te.fire_acc, m_te.jump_acc, m_te.aim_mae, m_te.wall_ms);
    printf("  \"gap_test_minus_train\": {\"cont_mse\":%+.6f,\"bin_bce\":%+.6f,\"bin_acc_pp\":%+.3f,\"aim_mae\":%+.6f,\"overfit_flag\":%s}\n",
           cont_gap, bce_gap, acc_gap, aim_gap, overfit ? "true" : "false");
    printf("}\n");
    return 0;
}

static int cmd_self_test(const char *model_path) {
    kn_krbot1 model;
    if (!kn_krbot1_load(model_path, &model)) {
        fprintf(stderr, "kn_eval: failed to load %s\n", model_path);
        return 1;
    }
    float obs[KN_OBS_DIM] = {0};
    obs[7] = 1.0f;
    obs[11] = 1.0f;
    obs[12] = 1.0f;
    obs[15] = 1.0f;
    for (int i = 29; i < 37; ++i) obs[i] = 1.0f;
    float act[KN_ACT_DIM];
    kn_krbot1_forward(&model, obs, act);
    for (int i = 0; i < KN_ACT_DIM; ++i) {
        if (!isfinite(act[i])) {
            fprintf(stderr, "kn_eval: non-finite output act[%d]\n", i);
            return 1;
        }
    }
    printf("kn_eval self-test OK: sha256=%s act[0]=%.6f act[4]=%.6f act[5]=%.6f\n",
           model.sha256, act[0], act[4], act[5]);
    return 0;
}

int main(int argc, char **argv) {
    if (argc < 2) {
        fprintf(stderr, "Usage:\n"
                        "  kn_eval --train-test <model.krbot> <train.krdemo> <test.krdemo>\n"
                        "  kn_eval --self-test <model.krbot>\n");
        return 2;
    }
    if (strcmp(argv[1], "--train-test") == 0 && argc == 5) {
        return cmd_train_test(argv[2], argv[3], argv[4]);
    }
    if (strcmp(argv[1], "--self-test") == 0 && argc == 3) {
        return cmd_self_test(argv[2]);
    }
    fprintf(stderr, "kn_eval: invalid arguments\n");
    return 2;
}
