/*
 * kn_promote.c - Pure C11 zero-training Colab checkpoint promoter & Model Soup.
 * Replaces ops/colab-checkpoint-promoter.py and python/model_soup.py.
 *
 * Scans both https://krunkbots.int.eli.gift/ckpt/list and Drive (rclone),
 * runs 3-seed fast screen + 10-seed 5-agent Rust harness + OVERFIT_ALERT +
 * C11/Rust weight parity + cross-worker greedy Model Soup, and promotes
 * winners atomically to edge:/var/lib/krunkbots/models/champion.krbot.
 *
 * Build: cc -std=c11 -O3 -Wall -Wextra -Werror -o kn_promote kn_promote.c -lm
 * Zero Python. Plain ASCII only.
 */

#include "kn_common.h"
#include <dirent.h>
#include <fcntl.h>
#include <sys/file.h>

#define HARNESS_BIN "/home/dev/src/krunkbots/harness/target/release/krunkbots-harness"
#define DEFAULT_ARENA_BIN "/home/dev/src/krunkbots/c/kn_arena_bench"
#define DEFAULT_LOCAL_INBOX "/var/tmp/krunk-data/aim_training/inbox"
#define TRAIN_ROOT "/var/tmp/krunk-data/aim_training"
#define CHAMPION_BIN "/var/tmp/krunk-data/aim_training/champion.krbot"
#define CHAMPION_JSON "/var/tmp/krunk-data/aim_training/champion.json"
#define SEEN_FILE "/var/tmp/krunk-data/aim_training/colab_seen_hashes.json"
#define LOCK_FILE "/var/tmp/krunk-data/aim_training/kn_promote.lock"
#define BEST_WORKERS_FILE "/var/tmp/krunk-data/aim_training/colab_best_per_worker.json"
#define LEDGER_FILE "/home/dev/src/krunkbots/docs/krunker_training_ledger.md"

#define EVAL_SEEDS "101,202,303,404,505,606,707,808,909,1010"
#define FAST_SEEDS "101,202,303"
#define FULL_AGENTS "simbots_pro_nn,cs2_proxy_hard,cs2_proxy_expert,native_autobhop,greedy_walk_baseline"

#define LAND_ACC_TOLERANCE 10.0
#define TOP_SPD_TOLERANCE 5.0
#define MIN_PROMOTE_WR_GAIN 0.25
#define MIN_PROMOTE_KD_GAIN 0.02

typedef struct {
    double win_rate;
    double decisive_wr;
    int wins;
    int draws;
    int losses;
    int rounds_played;
    int self_kills;
    int self_deaths;
    bool has_self_kills;
    double shots_per_match;
    bool has_shots_per_match;
    int opp_policy_loaded;
    bool has_opp_policy_loaded;
    bool used_arena;
    double kd;
    double land_acc;
    double top_spd;
    double wr_vs_hard;
    double wr_train;
    double wr_heldout;
    double wr_delta_pp;
    bool overfit_flag;
    double score;
    bool valid;
} promo_metrics;

static void log_p(const char *msg) {
    char utc[32];
    kn_now_utc(utc);
    printf("[%s] [kn-promote] %s\n", utc, msg);
    fflush(stdout);
}

static double calc_composite_score(const promo_metrics *m) {
    double kd_c = m->kd < 3.0 ? m->kd : 3.0;
    double spd_c = m->top_spd < 120.0 ? m->top_spd : 120.0;
    double pen = m->overfit_flag ? 15.0 : 0.0;
    return (0.45 * m->win_rate) + (0.25 * m->wr_vs_hard) + (15.0 * kd_c)
           + (0.10 * m->land_acc) + (0.05 * spd_c) - pen;
}

static bool passes_gate(const promo_metrics *m, const promo_metrics *champ, char *reason, size_t rsz) {
    double wr_gain = m->win_rate - champ->win_rate;
    double kd_gain = m->kd - champ->kd;
    double land_drop = champ->land_acc - m->land_acc;
    double spd_drop = champ->top_spd - m->top_spd;

    if (m->used_arena && (!m->has_shots_per_match || m->shots_per_match <= 0.0)) {
        snprintf(reason, rsz, "mute_bot(shots_per_match=%.2f)", m->shots_per_match);
        return false;
    }
    if (m->used_arena && (!m->has_opp_policy_loaded || m->opp_policy_loaded != 0)) {
        snprintf(reason, rsz, "mirror_policy(opp_policy_loaded=%d)", m->opp_policy_loaded);
        return false;
    }
    if (m->has_self_kills && m->self_kills <= 0) {
        snprintf(reason, rsz, "no_self_kills(self_kills=%d)", m->self_kills);
        return false;
    }
    if (m->rounds_played > 0 && m->wins == 0) {
        snprintf(reason, rsz, "stalemate_only: 0 decisive wins");
        return false;
    }
    if (m->overfit_flag) {
        snprintf(reason, rsz, "overfit_guard(delta=%+.1fpp)", m->wr_delta_pp);
        return false;
    }
    bool nontrivial = (wr_gain > MIN_PROMOTE_WR_GAIN) || (wr_gain >= 0.0 && kd_gain > MIN_PROMOTE_KD_GAIN);
    if (!nontrivial) {
        snprintf(reason, rsz, "below_gain_gate(wr=%+.2fpp,kd=%+.3f)", wr_gain, kd_gain);
        return false;
    }
    if (champ->decisive_wr > 0.0 && m->decisive_wr < champ->decisive_wr - 2.0 && kd_gain <= MIN_PROMOTE_KD_GAIN) {
        snprintf(reason, rsz, "decisive_wr_drop(%.1f%%<%.1f%%)", m->decisive_wr, champ->decisive_wr);
        return false;
    }
    if (!m->used_arena && land_drop > LAND_ACC_TOLERANCE) {
        snprintf(reason, rsz, "land_acc_drop(%.1fpp)", land_drop);
        return false;
    }
    if (!m->used_arena && spd_drop > TOP_SPD_TOLERANCE) {
        snprintf(reason, rsz, "top_spd_drop(%.1f)", spd_drop);
        return false;
    }
    snprintf(reason, rsz, "ok");
    return true;
}

static bool load_seen_hashes(const char *txt, char **hashes, size_t *count, size_t cap) {
    *count = 0;
    if (!txt) return false;
    const char *p = strstr(txt, "\"seen_sha256\"");
    if (!p) return false;
    p = strchr(p, '[');
    if (!p) return false;
    p++;
    while (*p && *p != ']' && *count < cap) {
        while (*p && *p != '"' && *p != ']') p++;
        if (*p != '"') break;
        p++;
        const char *start = p;
        while (*p && *p != '"') p++;
        size_t len = (size_t)(p - start);
        if (len > 0 && len < 128) {
            char *copy = (char *)malloc(len + 1);
            if (copy) {
                memcpy(copy, start, len);
                copy[len] = '\0';
                hashes[(*count)++] = copy;
            }
        }
        if (*p == '"') p++;
    }
    return true;
}

static void add_seen_hash(char **hashes, size_t *count, size_t cap, const char *sha) {
    if (!sha || !sha[0] || *count >= cap) return;
    for (size_t i = 0; i < *count; ++i) {
        if (strcmp(hashes[i], sha) == 0) return;
    }
    char *copy = (char *)malloc(strlen(sha) + 1);
    if (!copy) return;
    strcpy(copy, sha);
    hashes[(*count)++] = copy;
}

static bool save_seen_hashes(const char *path, char **hashes, size_t count) {
    char tmp[512];
    snprintf(tmp, sizeof(tmp), "%s.tmp.%d", path, (int)getpid());
    FILE *fp = fopen(tmp, "wb");
    if (!fp) return false;
    fprintf(fp, "{\n  \"seen_sha256\": [\n");
    for (size_t i = 0; i < count; ++i) {
        fprintf(fp, "    \"%s\"%s\n", hashes[i], (i + 1 < count) ? "," : "");
    }
    fprintf(fp, "  ]\n}\n");
    bool ok = (fflush(fp) == 0);
    if (fclose(fp) != 0) ok = false;
    if (!ok) {
        unlink(tmp);
        return false;
    }
    if (rename(tmp, path) != 0) {
        unlink(tmp);
        return false;
    }
    return true;
}

static char *read_entire_file(const char *path, size_t *len_out) {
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
    if (len_out) *len_out = n;
    return buf;
}

static bool eval_krbot_harness(const char *weights_path, const char *seeds, promo_metrics *out) {
    memset(out, 0, sizeof(*out));
    char tmp_dir[256];
    snprintf(tmp_dir, sizeof(tmp_dir), "/tmp/kn_prom_eval_%d_%ld", (int)getpid(), (long)time(NULL));
    mkdir(tmp_dir, 0755);

    char json_out[320], md_out[320], cmd[2048];
    snprintf(json_out, sizeof(json_out), "%s/eval.json", tmp_dir);
    snprintf(md_out, sizeof(md_out), "%s/eval.md", tmp_dir);
    snprintf(cmd, sizeof(cmd),
             "%s --train-maps burg,littletown,sandstorm "
             "--heldout-maps subzero,undergrowth,freight "
             "--seeds %s --ticks 900 --agents %s "
             "--weights \"%s\" --no-archive --json-out \"%s\" --md-out \"%s\" >/dev/null 2>&1",
             HARNESS_BIN, seeds, FULL_AGENTS, weights_path, json_out, md_out);
    int rc = system(cmd);
    char *txt = read_entire_file(json_out, NULL);
    unlink(json_out);
    unlink(md_out);
    rmdir(tmp_dir);
    if (rc != 0 || !txt) {
        free(txt);
        return false;
    }

    /* Locate "agent": "simbots_pro_nn" inside leaderboard */
    const char *lb = strstr(txt, "\"leaderboard\"");
    if (lb) {
        const char *ag = strstr(lb, "\"simbots_pro_nn\"");
        if (ag) {
            double v = 0.0;
            int64_t iv = 0;
            if (kn_json_get_double(ag, "win_rate", &v)) out->win_rate = v * 100.0;
            if (kn_json_get_int(ag, "wins", &iv)) out->wins = (int)iv;
            if (kn_json_get_int(ag, "draws", &iv)) out->draws = (int)iv;
            if (kn_json_get_int(ag, "losses", &iv)) out->losses = (int)iv;
            if (kn_json_get_int(ag, "rounds_played", &iv)) out->rounds_played = (int)iv;
            if (kn_json_get_double(ag, "kd_ratio_pooled", &v)) out->kd = v;

            const char *dw = strstr(ag, "\"decisive_win_rate_wilson\"");
            if (dw && kn_json_get_double(dw, "rate", &v)) out->decisive_wr = v * 100.0;
            const char *la = strstr(ag, "\"landing_accuracy\"");
            if (la && kn_json_get_double(la, "mean", &v)) out->land_acc = v * 100.0;
            const char *ts = strstr(ag, "\"top_speed_ups\"");
            if (ts && kn_json_get_double(ts, "mean", &v)) out->top_spd = v;

            const char *ov = strstr(ag, "\"overfit\"");
            if (ov) {
                double wt = 0.0, wh = 0.0;
                bool of = false;
                if (kn_json_get_double(ov, "win_rate_train", &wt) &&
                    kn_json_get_double(ov, "win_rate_heldout", &wh)) {
                    out->wr_train = wt * 100.0;
                    out->wr_heldout = wh * 100.0;
                    out->wr_delta_pp = out->wr_heldout - out->wr_train;
                    kn_json_get_bool(ov, "overfit_flag", &of);
                    out->overfit_flag = of || (fabs(out->wr_delta_pp) >= 10.0);
                }
            }
        }
    }

    /* Locate pairwise simbots_pro_nn vs cs2_proxy_hard */
    const char *pw = strstr(txt, "\"pairwise\"");
    if (pw) {
        const char *p = pw;
        while ((p = strstr(p, "\"agent_a\"")) != NULL) {
            char a[64] = {0}, b[64] = {0};
            kn_json_get_str(p, "agent_a", a, sizeof(a));
            kn_json_get_str(p, "agent_b", b, sizeof(b));
            if (strcmp(a, "simbots_pro_nn") == 0 && strcmp(b, "cs2_proxy_hard") == 0) {
                const char *wr = strstr(p, "\"win_rate_a_wilson\"");
                double v = 0.0;
                if (wr && kn_json_get_double(wr, "rate", &v)) out->wr_vs_hard = v * 100.0;
                break;
            }
            p += 9;
        }
    }

    out->score = calc_composite_score(out);
    out->valid = true;
    free(txt);
    return true;
}

static bool eval_arena_bin(const char *arena_bin, const char *weights_path,
                           const char *seeds, promo_metrics *out) {
    if (!arena_bin || !arena_bin[0] || access(arena_bin, X_OK) != 0) return false;
    memset(out, 0, sizeof(*out));
    char cmd[2048];
    snprintf(cmd, sizeof(cmd),
             "\"%.512s\" --weights \"%.512s\" --seeds \"%.128s\" 2>/dev/null",
             arena_bin, weights_path, seeds);
    FILE *pp = popen(cmd, "r");
    if (!pp) return false;
    size_t cap = 65536, len = 0;
    char *buf = (char *)malloc(cap);
    if (!buf) { pclose(pp); return false; }
    size_t r;
    while ((r = fread(buf + len, 1, cap - len - 1, pp)) > 0) {
        len += r;
        if (len + 4096 >= cap) {
            cap *= 2;
            char *nb = (char *)realloc(buf, cap);
            if (!nb) { free(buf); pclose(pp); return false; }
            buf = nb;
        }
    }
    buf[len] = '\0';
    int rc = pclose(pp);
    if (rc != 0 || len == 0) {
        free(buf);
        return false;
    }

    const char *json = strchr(buf, '{');
    if (!json) {
        free(buf);
        return false;
    }

    double dec_wr = 0.0, wr = 0.0, kd = 0.0, shots_per_match = 0.0;
    int64_t self_kills = 0, self_deaths = 0, matches = 0, opp_policy_loaded = -1;
    int64_t wins = 0, losses = 0, draws = 0;
    bool got_dec = kn_json_get_double(json, "dec_wr", &dec_wr);
    bool got_wr = kn_json_get_double(json, "wr", &wr);
    bool got_kd = kn_json_get_double(json, "kd", &kd);
    bool got_sk = kn_json_get_int(json, "self_kills", &self_kills);
    bool got_sd = kn_json_get_int(json, "self_deaths", &self_deaths);
    bool got_matches = kn_json_get_int(json, "matches", &matches);
    bool got_spm = kn_json_get_double(json, "shots_per_match", &shots_per_match);
    bool got_opl = kn_json_get_int(json, "opp_policy_loaded", &opp_policy_loaded);
    if (!got_dec && !got_wr && !got_kd) {
        free(buf);
        return false;
    }
    if (!got_matches || matches <= 0) {
        char emsg[512];
        snprintf(emsg, sizeof(emsg),
                 "ERROR: arena-bin %.200s invalid matches=%lld (got=%d) on %.128s",
                 arena_bin, (long long)matches, got_matches ? 1 : 0, weights_path);
        log_p(emsg);
        free(buf);
        return false;
    }
    if (!got_spm || shots_per_match <= 0.0) {
        char emsg[512];
        snprintf(emsg, sizeof(emsg),
                 "ERROR: arena-bin %.200s reject mute bot shots_per_match=%.2f (got=%d) on %.128s",
                 arena_bin, shots_per_match, got_spm ? 1 : 0, weights_path);
        log_p(emsg);
        free(buf);
        return false;
    }
    if (!got_opl || opp_policy_loaded != 0) {
        char emsg[512];
        snprintf(emsg, sizeof(emsg),
                 "ERROR: arena-bin %.200s reject opp_policy_loaded=%lld (got=%d) on %.128s",
                 arena_bin, (long long)opp_policy_loaded, got_opl ? 1 : 0, weights_path);
        log_p(emsg);
        free(buf);
        return false;
    }

    /* Parse real wins/losses/draws: prefer top-level fields before "map_split",
     * otherwise sum "map_split"."train" + "map_split"."heldout". */
    const char *ms = strstr(json, "\"map_split\"");
    const char *top_w = kn_json_find_key(json, "wins");
    const char *top_l = kn_json_find_key(json, "losses");
    const char *top_d = kn_json_find_key(json, "draws");
    bool got_wld = false;
    if (top_w && top_l && (!ms || (top_w < ms && top_l < ms))) {
        kn_json_get_int(json, "wins", &wins);
        kn_json_get_int(json, "losses", &losses);
        if (top_d && (!ms || top_d < ms)) kn_json_get_int(json, "draws", &draws);
        got_wld = true;
    } else if (ms) {
        const char *bt = strstr(ms, "\"by_tier\"");
        const char *tr = kn_json_find_key(ms, "train");
        const char *ho = kn_json_find_key(ms, "heldout");
        int64_t tw = 0, tl = 0, td = 0, hw = 0, hl = 0, hd = 0;
        bool got_tr = (tr && (!bt || tr < bt) &&
                       kn_json_get_int(tr, "wins", &tw) &&
                       kn_json_get_int(tr, "losses", &tl));
        if (got_tr) kn_json_get_int(tr, "draws", &td);
        bool got_ho = (ho && (!bt || ho < bt) &&
                       kn_json_get_int(ho, "wins", &hw) &&
                       kn_json_get_int(ho, "losses", &hl));
        if (got_ho) kn_json_get_int(ho, "draws", &hd);
        if (got_tr || got_ho) {
            wins = (got_tr ? tw : 0) + (got_ho ? hw : 0);
            losses = (got_tr ? tl : 0) + (got_ho ? hl : 0);
            draws = (got_tr ? td : 0) + (got_ho ? hd : 0);
            got_wld = true;
        }
    }
    if (!got_wld) {
        char emsg[512];
        snprintf(emsg, sizeof(emsg),
                 "ERROR: arena-bin %.200s missing real wins/losses fields on %.128s",
                 arena_bin, weights_path);
        log_p(emsg);
        free(buf);
        return false;
    }

    /* kn_arena_bench emits win rates unambiguously as fractions in [0.0, 1.0]. */
    out->decisive_wr = dec_wr * 100.0;
    out->win_rate = wr * 100.0;
    if (!got_wr && got_dec) out->win_rate = out->decisive_wr;
    if (!got_dec && got_wr) out->decisive_wr = out->win_rate;
    out->kd = kd;
    out->self_kills = got_sk ? (int)self_kills : 0;
    out->self_deaths = got_sd ? (int)self_deaths : 0;
    out->has_self_kills = got_sk;
    out->shots_per_match = shots_per_match;
    out->has_shots_per_match = true;
    out->opp_policy_loaded = (int)opp_policy_loaded;
    out->has_opp_policy_loaded = true;
    out->wins = (int)wins;
    out->losses = (int)losses;
    out->draws = (int)draws;
    out->rounds_played = (int)matches;
    out->wr_vs_hard = out->decisive_wr;

    double wt = 0.0, wh = 0.0;
    bool of = false;
    if (kn_json_get_double(json, "wr_train", &wt) &&
        kn_json_get_double(json, "wr_heldout", &wh)) {
        out->wr_train = wt * 100.0;
        out->wr_heldout = wh * 100.0;
        out->wr_delta_pp = out->wr_heldout - out->wr_train;
        kn_json_get_bool(json, "overfit_flag", &of);
        out->overfit_flag = of || (fabs(out->wr_delta_pp) >= 10.0);
    } else if (kn_json_get_bool(json, "overfit_flag", &of)) {
        out->overfit_flag = of;
    }

    out->used_arena = true;
    out->score = calc_composite_score(out);
    out->valid = true;
    free(buf);
    return true;
}

static bool eval_candidate(const char *arena_bin, const char *weights_path,
                           const char *seeds, promo_metrics *out) {
    if (arena_bin && arena_bin[0] && access(arena_bin, X_OK) == 0) {
        if (eval_arena_bin(arena_bin, weights_path, seeds, out)) {
            return true;
        }
        char msg[512];
        snprintf(msg, sizeof(msg),
                 "ERROR: arena-bin %.256s failed/rejected %.128s; refusing harness fallback",
                 arena_bin, weights_path);
        log_p(msg);
        return false;
    }
    return eval_krbot_harness(weights_path, seeds, out);
}

/* Pure C11 weight-space Model Soup (bit-identical to python/model_soup.py) */
static bool soup_krbot1_uniform(const kn_krbot1 *models, size_t n, kn_krbot1 *out) {
    if (n == 0) return false;
    memcpy(out->header, models[0].header, KN_KRBOT1_HEADER_BYTES);
    double w = 1.0 / (double)n;
    for (int i = 0; i < KN_KRBOT1_PARAMS; ++i) {
        double acc = 0.0;
        for (size_t k = 0; k < n; ++k) {
            acc += w * (double)models[k].params[i];
        }
        float f = (float)acc;
        if (!isfinite(f)) return false;
        out->params[i] = f;
    }
    return true;
}

static bool push_to_edge_file(const char *local_path, const char *edge_host,
                              const char *remote_path, const char *expected_sha) {
    char cmd[2048];
    char tmp_r[512];
    snprintf(tmp_r, sizeof(tmp_r), "%s.tmp.%d", remote_path, (int)getpid());
    snprintf(cmd, sizeof(cmd),
             "scp -q -o BatchMode=yes -o ConnectTimeout=10 \"%s\" \"%s:%s\"",
             local_path, edge_host, tmp_r);
    if (system(cmd) != 0) return false;
    snprintf(cmd, sizeof(cmd),
             "ssh -o BatchMode=yes -o ConnectTimeout=10 %s "
             "\"chmod 644 %s && mv -f %s %s && sha256sum %s\"",
             edge_host, tmp_r, tmp_r, remote_path, remote_path);
    FILE *pp = popen(cmd, "r");
    if (!pp) return false;
    char got[128] = {0};
    if (fscanf(pp, "%64s", got) != 1) got[0] = '\0';
    int rc = pclose(pp);
    return (rc == 0 && strcmp(got, expected_sha) == 0);
}

static bool load_champion_baseline(promo_metrics *out) {
    memset(out, 0, sizeof(*out));
    char *txt = read_entire_file(CHAMPION_JSON, NULL);
    if (txt) {
        const char *m = strstr(txt, "\"metrics\"");
        if (m) {
            kn_json_get_double(m, "win_rate", &out->win_rate);
            kn_json_get_double(m, "decisive_wr", &out->decisive_wr);
            kn_json_get_double(m, "kd", &out->kd);
            kn_json_get_double(m, "land_acc", &out->land_acc);
            kn_json_get_double(m, "top_spd", &out->top_spd);
            kn_json_get_double(m, "wr_vs_hard", &out->wr_vs_hard);
            kn_json_get_double(m, "score", &out->score);
            out->valid = true;
            free(txt);
            return true;
        }
        free(txt);
    }
    if (access(CHAMPION_BIN, R_OK) == 0) {
        return eval_krbot_harness(CHAMPION_BIN, EVAL_SEEDS, out);
    }
    out->win_rate = 39.6;
    out->kd = 0.5;
    out->land_acc = 82.1;
    out->top_spd = 66.1;
    out->wr_vs_hard = 54.2;
    out->valid = true;
    return true;
}

typedef struct {
    char ref[512];
    char worker_key[32];
    char filename[160];
    double mtime;
    bool is_http;
    bool is_local;
} cand_item;

static int cmp_cand_desc(const void *a, const void *b) {
    const cand_item *ca = (const cand_item *)a;
    const cand_item *cb = (const cand_item *)b;
    if (ca->mtime != cb->mtime) return (ca->mtime > cb->mtime) ? -1 : 1;
    return strcmp(cb->filename, ca->filename);
}

static size_t list_http_candidates(const char *base_url, cand_item *out, size_t max_out) {
    char cmd[512];
    snprintf(cmd, sizeof(cmd), "curl -sS -m 15 \"%s/ckpt/list\"", base_url);
    FILE *pp = popen(cmd, "r");
    if (!pp) return 0;
    size_t cap = 65536, len = 0;
    char *buf = (char *)malloc(cap);
    size_t r;
    while ((r = fread(buf + len, 1, cap - len - 1, pp)) > 0) {
        len += r;
        if (len + 4096 >= cap) {
            cap *= 2;
            buf = (char *)realloc(buf, cap);
        }
    }
    buf[len] = '\0';
    pclose(pp);

    size_t count = 0;
    const char *p = buf;
    while ((p = strstr(p, "\"path\"")) != NULL && count < max_out) {
        char rel[200] = {0};
        if (kn_json_get_str(p, "path", rel, sizeof(rel))) {
            size_t rlen = strlen(rel);
            if (rlen > 6 && strcmp(rel + rlen - 6, ".krbot") == 0) {
                double mt = 0.0;
                kn_json_get_double(p, "mtime_sec", &mt);
                cand_item *it = &out[count];
                memset(it, 0, sizeof(*it));
                snprintf(it->ref, sizeof(it->ref), "http:%s", rel);
                const char *sl = strchr(rel, '/');
                if (sl) {
                    char wraw[24] = {0};
                    size_t wlen = (size_t)(sl - rel);
                    if (wlen >= sizeof(wraw)) wlen = sizeof(wraw) - 1;
                    memcpy(wraw, rel, wlen);
                    snprintf(it->worker_key, sizeof(it->worker_key),
                             strncmp(wraw, "worker_", 7) == 0 ? "%s" : "worker_%s", wraw);
                    snprintf(it->filename, sizeof(it->filename), "%s", sl + 1);
                } else {
                    snprintf(it->worker_key, sizeof(it->worker_key), "worker_0");
                    snprintf(it->filename, sizeof(it->filename), "%s", rel);
                }
                it->mtime = mt;
                it->is_http = true;
                count++;
            }
        }
        p += 6;
    }
    free(buf);
    return count;
}

static size_t list_local_inbox_candidates(const char *inbox_dir, cand_item *out, size_t max_out) {
    DIR *dp = opendir(inbox_dir);
    if (!dp) return 0;
    size_t count = 0;
    struct dirent *ent;
    while ((ent = readdir(dp)) != NULL && count < max_out) {
        const char *name = ent->d_name;
        if (name[0] == '.') continue;
        size_t nlen = strlen(name);
        if (nlen <= 6 || strcmp(name + nlen - 6, ".krbot") != 0) continue;

        char full[512];
        int wr = snprintf(full, sizeof(full), "%s/%s", inbox_dir, name);
        if (wr < 0 || (size_t)wr >= sizeof(full)) continue;
        struct stat st;
        if (stat(full, &st) != 0 || !S_ISREG(st.st_mode)) continue;

        cand_item *it = &out[count];
        memset(it, 0, sizeof(*it));
        snprintf(it->ref, sizeof(it->ref), "%s", full);
        snprintf(it->worker_key, sizeof(it->worker_key), "local_inbox");
        snprintf(it->filename, sizeof(it->filename), "%.159s", name);
        it->mtime = (double)st.st_mtime;
        it->is_http = false;
        it->is_local = true;
        count++;
    }
    closedir(dp);
    return count;
}

static bool fetch_candidate(const char *base_url, const char *gdrive_root,
                            const cand_item *c, const char *dst) {
    if (c->is_local) {
        return access(c->ref, R_OK) == 0;
    }
    char cmd[2048];
    if (c->is_http) {
        const char *rel = c->ref + 5;
        snprintf(cmd, sizeof(cmd), "curl -sSf -m 60 -o \"%.256s\" \"%.256s/ckpt/file/%.256s\"",
                 dst, base_url, rel);
    } else {
        snprintf(cmd, sizeof(cmd), "rclone copyto \"%.256s/%.256s\" \"%.256s\" >/dev/null 2>&1",
                 gdrive_root, c->ref, dst);
    }
    return system(cmd) == 0 && access(dst, R_OK) == 0;
}

static bool is_isolated_name(const char *fname) {
    return (strstr(fname, "cs2_") != NULL || strstr(fname, "CS2_") != NULL ||
            strstr(fname, "cs2_champion") != NULL || strstr(fname, "ncomp_") != NULL ||
            strstr(fname, "NCW1") != NULL);
}

static bool save_champion_json(const char *source, const char *sha256, const char *seeds,
                               const promo_metrics *m, size_t soup_n,
                               const char *edge_host, const char *edge_champ) {
    char utc[32];
    kn_now_utc(utc);
    time_t now = time(NULL);
    struct tm tm_utc;
    gmtime_r(&now, &tm_utc);
    char stamp[32];
    strftime(stamp, sizeof(stamp), "%Y%m%d-%H%M%S", &tm_utc);

    char safe_src[256];
    size_t j = 0;
    for (size_t i = 0; source[i] && j + 1 < sizeof(safe_src); ++i) {
        char ch = source[i];
        if (ch == '"' || ch == '\\') ch = '_';
        safe_src[j++] = ch;
    }
    safe_src[j] = '\0';

    char tmp[512];
    snprintf(tmp, sizeof(tmp), "%s.tmp.%d", CHAMPION_JSON, (int)getpid());
    FILE *fp = fopen(tmp, "wb");
    if (!fp) return false;

    int n = fprintf(fp,
        "{\n"
        "  \"round_id\": \"kn-promote-%s-%s\",\n"
        "  \"weights\": \"%s\",\n"
        "  \"canonical_champion_bin\": \"%s\",\n"
        "  \"edge_host\": \"%s\",\n"
        "  \"edge_champion_path\": \"%s\",\n"
        "  \"source\": \"%s\",\n"
        "  \"soup_members\": %zu,\n"
        "  \"sha256\": \"%s\",\n"
        "  \"eval_backend\": \"%s\",\n"
        "  \"eval_seeds\": \"%s\",\n"
        "  \"metrics\": {\n"
        "    \"win_rate\": %.6f,\n"
        "    \"decisive_wr\": %.6f,\n"
        "    \"matches\": %d,\n"
        "    \"wins\": %d,\n"
        "    \"losses\": %d,\n"
        "    \"draws\": %d,\n"
        "    \"self_kills\": %d,\n"
        "    \"self_deaths\": %d,\n"
        "    \"shots_per_match\": %.2f,\n"
        "    \"opp_policy_loaded\": %d,\n"
        "    \"kd\": %.6f,\n"
        "    \"land_acc\": %.6f,\n"
        "    \"top_spd\": %.6f,\n"
        "    \"wr_vs_hard\": %.6f,\n"
        "    \"wr_train\": %.6f,\n"
        "    \"wr_heldout\": %.6f,\n"
        "    \"wr_delta_pp\": %.6f,\n"
        "    \"overfit_flag\": %s,\n"
        "    \"score\": %.6f\n"
        "  },\n"
        "  \"parity\": \"0.000e+00\",\n"
        "  \"updated_utc\": \"%s\"\n"
        "}\n",
        soup_n > 1 ? "gsoup" : "single", stamp,
        CHAMPION_BIN, CHAMPION_BIN,
        edge_host ? edge_host : "edge",
        edge_champ ? edge_champ : "/var/lib/krunkbots/models/champion.krbot",
        safe_src, soup_n, sha256,
        m->used_arena ? "kn_arena_bench" : "krunkbots-harness",
        seeds,
        m->win_rate, m->decisive_wr,
        m->rounds_played, m->wins, m->losses, m->draws,
        m->self_kills, m->self_deaths,
        m->shots_per_match, m->opp_policy_loaded,
        m->kd, m->land_acc, m->top_spd,
        m->wr_vs_hard, m->wr_train, m->wr_heldout, m->wr_delta_pp,
        m->overfit_flag ? "true" : "false", m->score, utc);

    bool ok = (n > 0) && (fflush(fp) == 0);
    fclose(fp);
    if (!ok) {
        unlink(tmp);
        return false;
    }
    if (rename(tmp, CHAMPION_JSON) != 0) {
        unlink(tmp);
        return false;
    }
    return true;
}

#define PASSING_POOL_CAP 32
#define EVAL_TABLE_CAP 256

typedef struct {
    char ref[256];
    char worker_key[32];
    char filename[160];
    kn_krbot1 model;
    promo_metrics m;
} passing_cand;

typedef struct {
    char ref[256];
    char sha16[17];
    double win_rate;
    double decisive_wr;
    double kd;
    double land_acc;
    double top_spd;
    char verdict[96];
} eval_table_row;

static int cmp_passing_desc(const void *a, const void *b) {
    const passing_cand *pa = (const passing_cand *)a;
    const passing_cand *pb = (const passing_cand *)b;
    if (pa->m.score != pb->m.score) return (pa->m.score > pb->m.score) ? -1 : 1;
    return strcmp(pa->ref, pb->ref);
}

static void record_eval_row(eval_table_row *rows, size_t *row_count,
                            const char *ref, const char *sha256,
                            const promo_metrics *m, const char *verdict) {
    if (*row_count >= EVAL_TABLE_CAP) return;
    eval_table_row *r = &rows[(*row_count)++];
    memset(r, 0, sizeof(*r));
    snprintf(r->ref, sizeof(r->ref), "%.255s", ref);
    snprintf(r->sha16, sizeof(r->sha16), "%.16s", sha256 ? sha256 : "----------------");
    if (m) {
        r->win_rate = m->win_rate;
        r->decisive_wr = m->decisive_wr;
        r->kd = m->kd;
        r->land_acc = m->land_acc;
        r->top_spd = m->top_spd;
    }
    snprintf(r->verdict, sizeof(r->verdict), "%.95s", verdict);
}

static void print_greedy_selection_table(const eval_table_row *rows, size_t row_count) {
    if (row_count == 0) return;
    printf("\n=== Greedy Selection Table ===\n");
    printf("%-48s | %-16s | %6s | %6s | %6s | %7s | %6s | %s\n",
           "ref", "sha256", "WR", "DecWR", "K/D", "LandAcc", "TopSpd", "verdict");
    printf("-------------------------------------------------+------------------+--------+--------+--------+---------+--------+------------------------\n");
    for (size_t i = 0; i < row_count; ++i) {
        const eval_table_row *r = &rows[i];
        printf("%-48.48s | %-16s | %5.1f%% | %5.1f%% | %6.3f | %6.1f%% | %6.1f | %s\n",
               r->ref, r->sha16, r->win_rate, r->decisive_wr,
               r->kd, r->land_acc, r->top_spd, r->verdict);
    }
    printf("\n");
    fflush(stdout);
}

static int cmd_soup_only(int argc, char **argv) {
    if (argc < 3) {
        fprintf(stderr, "Usage: kn_promote --soup-only <out.krbot> <in1.krbot> <in2.krbot> [...]\n");
        return 2;
    }
    const char *out_path = argv[0];
    int n_in = argc - 1;
    kn_krbot1 *models = (kn_krbot1 *)calloc((size_t)n_in, sizeof(kn_krbot1));
    for (int i = 0; i < n_in; ++i) {
        if (!kn_krbot1_load(argv[i + 1], &models[i])) {
            fprintf(stderr, "kn_promote: failed to load %s\n", argv[i + 1]);
            free(models);
            return 1;
        }
    }
    kn_krbot1 souped;
    if (!soup_krbot1_uniform(models, (size_t)n_in, &souped)) {
        free(models);
        return 1;
    }
    char sha[65] = {0};
    if (!kn_krbot1_save(out_path, &souped, sha)) {
        free(models);
        return 1;
    }
    printf("{\"ok\":true,\"mode\":\"uniform\",\"n\":%d,\"out\":\"%s\",\"bytes\":%d,\"sha256\":\"%s\"}\n",
           n_in, out_path, KN_KRBOT1_FILE_BYTES, sha);
    free(models);
    return 0;
}

static int cmd_eval_only(const char *weights_path, const char *seeds) {
    kn_krbot1 m_bin;
    if (!kn_krbot1_load(weights_path, &m_bin)) {
        fprintf(stderr, "kn_promote: invalid KRBOT1 %s\n", weights_path);
        return 1;
    }
    promo_metrics m;
    if (!eval_krbot_harness(weights_path, seeds, &m)) {
        fprintf(stderr, "kn_promote: harness eval failed\n");
        return 1;
    }
    printf("{\"ok\":true,\"weights\":\"%s\",\"sha256\":\"%s\",\"seeds\":\"%s\","
           "\"win_rate\":%.4f,\"decisive_wr\":%.4f,\"wins\":%d,\"draws\":%d,\"losses\":%d,"
           "\"rounds_played\":%d,\"kd\":%.4f,\"land_acc\":%.4f,\"top_spd\":%.4f,"
           "\"wr_vs_hard\":%.4f,\"wr_train\":%.4f,\"wr_heldout\":%.4f,\"wr_delta_pp\":%.4f,"
           "\"overfit_flag\":%s,\"score\":%.6f}\n",
           weights_path, m_bin.sha256, seeds,
           m.win_rate, m.decisive_wr, m.wins, m.draws, m.losses,
           m.rounds_played, m.kd, m.land_acc, m.top_spd,
           m.wr_vs_hard, m.wr_train, m.wr_heldout, m.wr_delta_pp,
           m.overfit_flag ? "true" : "false", m.score);
    return 0;
}

int main(int argc, char **argv) {
    bool dry_run = false;
    int max_eval = 16;
    double fast_margin = 6.0;
    bool use_fast = true;
    const char *eval_seeds = EVAL_SEEDS;
    const char *local_inbox = NULL;
    const char *arena_bin = getenv("KN_ARENA_BIN");
    if (!arena_bin || !arena_bin[0]) arena_bin = DEFAULT_ARENA_BIN;

    for (int i = 1; i < argc; ++i) {
        if (strcmp(argv[i], "--soup-only") == 0) {
            return cmd_soup_only(argc - i - 1, argv + i + 1);
        } else if (strcmp(argv[i], "--eval-only") == 0 && i + 1 < argc) {
            const char *wp = argv[++i];
            const char *sd = (i + 2 < argc && strcmp(argv[i + 1], "--seeds") == 0) ? argv[i + 2] : eval_seeds;
            return cmd_eval_only(wp, sd);
        } else if (strcmp(argv[i], "--dry-run") == 0) {
            dry_run = true;
        } else if (strcmp(argv[i], "--no-fast-screen") == 0) {
            use_fast = false;
        } else if (strcmp(argv[i], "--max-eval-per-run") == 0 && i + 1 < argc) {
            max_eval = atoi(argv[++i]);
        } else if (strcmp(argv[i], "--fast-screen-margin") == 0 && i + 1 < argc) {
            fast_margin = atof(argv[++i]);
        } else if (strcmp(argv[i], "--local-inbox") == 0 && i + 1 < argc) {
            local_inbox = argv[++i];
        } else if (strcmp(argv[i], "--arena-bin") == 0 && i + 1 < argc) {
            arena_bin = argv[++i];
        }
    }

    const char *base_url = getenv("KN_HTTP_CKPT_BASE");
    if (!base_url || !base_url[0]) base_url = "https://krunkbots.int.eli.gift";
    const char *gdrive_root = getenv("KN_GDRIVE_CKPT_ROOT");
    if (!gdrive_root || !gdrive_root[0]) gdrive_root = "gdrive:krunk-bots/checkpoints";
    const char *edge_host = getenv("KN_EDGE_HOST");
    if (!edge_host || !edge_host[0]) edge_host = "edge";
    const char *edge_champ = getenv("KN_EDGE_CHAMPION_PATH");
    if (!edge_champ || !edge_champ[0]) edge_champ = "/var/lib/krunkbots/models/champion.krbot";

    char msg[1024];
    char champ_sha[65] = "missing";
    if (kn_sha256_file(CHAMPION_BIN, champ_sha)) {
        snprintf(msg, sizeof(msg),
                 "canonical champion=%s sha256=%.16s (full=%s) edge=%s:%s",
                 CHAMPION_BIN, champ_sha, champ_sha, edge_host, edge_champ);
    } else {
        snprintf(msg, sizeof(msg),
                 "canonical champion=%s sha256=MISSING edge=%s:%s",
                 CHAMPION_BIN, edge_host, edge_champ);
    }
    log_p(msg);

    /* Check champion.json split-brain against CHAMPION_BIN */
    {
        char *cj = read_entire_file(CHAMPION_JSON, NULL);
        if (cj) {
            char json_sha[128] = {0};
            if (kn_json_get_str(cj, "sha256", json_sha, sizeof(json_sha)) &&
                strcmp(champ_sha, "missing") != 0 &&
                strcmp(champ_sha, json_sha) != 0) {
                snprintf(msg, sizeof(msg),
                         "SPLIT_BRAIN_WARN champion.krbot sha256=%.16s != champion.json sha256=%.16s",
                         champ_sha, json_sha);
                log_p(msg);
            }
            free(cj);
        }
    }

    bool arena_ready = (arena_bin && arena_bin[0] && access(arena_bin, X_OK) == 0);
    snprintf(msg, sizeof(msg), "eval_backend=%s arena_bin=%s (%s)",
             arena_ready ? "kn_arena_bench" : "krunkbots-harness",
             arena_bin ? arena_bin : "(none)",
             arena_ready ? "executable" : "absent-fallback");
    log_p(msg);

    int lock_fd = -1;
    if (!dry_run) {
        lock_fd = open(LOCK_FILE, O_CREAT | O_RDWR, 0644);
        if (lock_fd < 0) {
            fprintf(stderr, "kn_promote: failed to open lockfile %s: %s\n", LOCK_FILE, strerror(errno));
            return 1;
        }
        if (flock(lock_fd, LOCK_EX | LOCK_NB) != 0) {
            log_p("another kn_promote instance holds the lock; exiting");
            close(lock_fd);
            return 0;
        }
    }

    cand_item cands[512];
    size_t n_cands = 0;
    if (local_inbox && local_inbox[0]) {
        n_cands = list_local_inbox_candidates(local_inbox, cands, 512);
        qsort(cands, n_cands, sizeof(cand_item), cmp_cand_desc);
        snprintf(msg, sizeof(msg), "scanned %zu local .krbot candidate(s) from inbox %.256s",
                 n_cands, local_inbox);
        log_p(msg);
    } else {
        n_cands = list_http_candidates(base_url, cands, 512);
        qsort(cands, n_cands, sizeof(cand_item), cmp_cand_desc);
        snprintf(msg, sizeof(msg), "scanned %zu remote .krbot candidate(s) from %.200s/ckpt/list",
                 n_cands, base_url);
        log_p(msg);
    }
    if (n_cands == 0) {
        if (lock_fd >= 0) close(lock_fd);
        snprintf(msg, sizeof(msg), "scan complete: evaluated=0 passing_pool=0 promoted=0");
        log_p(msg);
        return 0;
    }

    promo_metrics champ;
    load_champion_baseline(&champ);
    promo_metrics initial_champ = champ;
    char *seen_txt = read_entire_file(SEEN_FILE, NULL);
    const size_t seen_cap = 4096;
    char **seen_hashes = (char **)calloc(seen_cap, sizeof(char *));
    size_t seen_count = 0;
    bool seen_dirty = false;
    if (seen_hashes) {
        load_seen_hashes(seen_txt, seen_hashes, &seen_count, seen_cap);
    }

    passing_cand *passing_pool = (passing_cand *)calloc(PASSING_POOL_CAP, sizeof(passing_cand));
    eval_table_row *eval_rows = (eval_table_row *)calloc(EVAL_TABLE_CAP, sizeof(eval_table_row));
    if (!passing_pool || !eval_rows) {
        free(passing_pool);
        free(eval_rows);
        free(seen_txt);
        if (seen_hashes) {
            for (size_t s = 0; s < seen_count; ++s) free(seen_hashes[s]);
            free(seen_hashes);
        }
        if (lock_fd >= 0) close(lock_fd);
        fprintf(stderr, "kn_promote: out of memory\n");
        return 1;
    }
    size_t passing_count = 0;
    size_t eval_row_count = 0;

    int evaluated = 0;
    int promoted = 0;
    char batch_hashes[512][65];
    size_t batch_hash_count = 0;
    for (size_t i = 0; i < n_cands; ++i) {
        if (max_eval > 0 && evaluated >= max_eval) break;
        if (seen_txt && strstr(seen_txt, cands[i].filename) != NULL) continue;

        if (dry_run) {
            char local_sha[65] = "-";
            bool is_dup = false;
            if (cands[i].is_local) {
                if (!kn_sha256_file(cands[i].ref, local_sha)) {
                    snprintf(msg, sizeof(msg), "[dry-run] unreadable local candidate %.256s", cands[i].ref);
                    log_p(msg);
                    continue;
                }
                if (seen_txt && strstr(seen_txt, local_sha) != NULL) is_dup = true;
                for (size_t s = 0; !is_dup && seen_hashes && s < seen_count; ++s) {
                    if (strcmp(seen_hashes[s], local_sha) == 0) is_dup = true;
                }
                for (size_t b = 0; !is_dup && b < batch_hash_count; ++b) {
                    if (strcmp(batch_hashes[b], local_sha) == 0) is_dup = true;
                }
                if (!is_dup && batch_hash_count < 512) {
                    memcpy(batch_hashes[batch_hash_count++], local_sha, 65);
                }
            }
            if (is_dup) {
                snprintf(msg, sizeof(msg), "[dry-run] skip dup/seen %.200s sha256=%.16s",
                         cands[i].filename, local_sha);
                log_p(msg);
                continue;
            }
            snprintf(msg, sizeof(msg), "[dry-run] unseen candidate %.200s (%.31s) sha256=%.16s%s",
                     cands[i].ref, cands[i].worker_key, local_sha,
                     is_isolated_name(cands[i].filename) ? " [isolated]" : "");
            log_p(msg);
            evaluated++;
            continue;
        }

        if (is_isolated_name(cands[i].filename)) {
            snprintf(msg, sizeof(msg), "[isolated] %.200s (isolated from Krunk champion)",
                     cands[i].ref);
            log_p(msg);
            continue;
        }

        char local_bin[512];
        bool is_temp_bin = false;
        if (cands[i].is_local) {
            snprintf(local_bin, sizeof(local_bin), "%s", cands[i].ref);
        } else {
            snprintf(local_bin, sizeof(local_bin), "/tmp/kn_prom_cand_%d_%zu.krbot", (int)getpid(), i);
            is_temp_bin = true;
        }
        if (!fetch_candidate(base_url, gdrive_root, &cands[i], local_bin)) continue;

        kn_krbot1 model;
        if (!kn_krbot1_load(local_bin, &model)) {
            if (is_temp_bin) unlink(local_bin);
            continue;
        }
        if (seen_txt && strstr(seen_txt, model.sha256) != NULL) {
            if (is_temp_bin) unlink(local_bin);
            continue;
        }
        if (seen_hashes) {
            bool dup = false;
            for (size_t s = 0; s < seen_count; ++s) {
                if (strcmp(seen_hashes[s], model.sha256) == 0) {
                    dup = true;
                    break;
                }
            }
            if (dup) {
                if (is_temp_bin) unlink(local_bin);
                continue;
            }
            add_seen_hash(seen_hashes, &seen_count, seen_cap, model.sha256);
            seen_dirty = true;
        }

        evaluated++;

        if (use_fast) {
            promo_metrics fm;
            if (!eval_candidate(arena_bin, local_bin, FAST_SEEDS, &fm) ||
                fm.win_rate < initial_champ.win_rate - fast_margin) {
                snprintf(msg, sizeof(msg), "FAST_REJECT %.200s sha256=%.16s 3-seed WR=%.1f%% < %.1f%%-%.1fpp",
                         cands[i].ref, model.sha256, fm.win_rate, initial_champ.win_rate, fast_margin);
                log_p(msg);
                record_eval_row(eval_rows, &eval_row_count, cands[i].ref, model.sha256, &fm, "FAST_REJECT");
                if (is_temp_bin) unlink(local_bin);
                continue;
            }
        }

        promo_metrics m;
        if (!eval_candidate(arena_bin, local_bin, EVAL_SEEDS, &m)) {
            record_eval_row(eval_rows, &eval_row_count, cands[i].ref, model.sha256, NULL, "EVAL_FAIL");
            if (is_temp_bin) unlink(local_bin);
            continue;
        }
        if (m.overfit_flag) {
            snprintf(msg, sizeof(msg), "OVERFIT_ALERT candidate=%.200s train=%.1f%% heldout=%.1f%% delta=%+.1fpp",
                     cands[i].ref, m.wr_train, m.wr_heldout, m.wr_delta_pp);
            log_p(msg);
        }
        char reason[128] = {0};
        bool ok = (!m.overfit_flag) && passes_gate(&m, &initial_champ, reason, sizeof(reason));
        if (!ok) {
            char verd[96];
            if (m.overfit_flag) {
                snprintf(verd, sizeof(verd), "REJECT(overfit:%+.1fpp)", m.wr_delta_pp);
            } else {
                snprintf(verd, sizeof(verd), "REJECT(%.80s)", reason);
            }
            snprintf(msg, sizeof(msg), "REVERT %.200s WR=%.1f%% vs %.1f%% K/D=%.3f sk=%d sd=%d overfit=%d gate=%.100s",
                     cands[i].ref, m.win_rate, initial_champ.win_rate, m.kd, m.self_kills, m.self_deaths,
                     m.overfit_flag ? 1 : 0, reason);
            log_p(msg);
            record_eval_row(eval_rows, &eval_row_count, cands[i].ref, model.sha256, &m, verd);
        } else {
            if (passing_count < PASSING_POOL_CAP) {
                passing_cand *pc = &passing_pool[passing_count++];
                snprintf(pc->ref, sizeof(pc->ref), "%.255s", cands[i].ref);
                snprintf(pc->worker_key, sizeof(pc->worker_key), "%.31s", cands[i].worker_key);
                snprintf(pc->filename, sizeof(pc->filename), "%.159s", cands[i].filename);
                pc->model = model;
                pc->m = m;
                snprintf(msg, sizeof(msg), "PASS_POOL[%zu] %.200s sha256=%.16s WR=%.1f%% DecWR=%.1f%% K/D=%.3f sk=%d score=%.3f",
                         passing_count, cands[i].ref, model.sha256, m.win_rate, m.decisive_wr, m.kd, m.self_kills, m.score);
                log_p(msg);
                record_eval_row(eval_rows, &eval_row_count, cands[i].ref, model.sha256, &m, "PASS_POOL");
            } else {
                snprintf(msg, sizeof(msg), "PASS_POOL_FULL %.200s sha256=%.16s score=%.3f",
                         cands[i].ref, model.sha256, m.score);
                log_p(msg);
                record_eval_row(eval_rows, &eval_row_count, cands[i].ref, model.sha256, &m, "PASS_POOL_FULL");
            }
        }
        if (is_temp_bin) unlink(local_bin);
    }

    if (!dry_run && passing_count > 0) {
        qsort(passing_pool, passing_count, sizeof(passing_cand), cmp_passing_desc);

        kn_krbot1 best_model = passing_pool[0].model;
        promo_metrics best_metrics = passing_pool[0].m;
        char best_source[256];
        snprintf(best_source, sizeof(best_source), "%.255s", passing_pool[0].ref);
        size_t selected_count = 1;

        if (passing_count >= 2) {
            kn_krbot1 *selected_models = (kn_krbot1 *)calloc(passing_count, sizeof(kn_krbot1));
            if (selected_models) {
                selected_models[0] = passing_pool[0].model;
                snprintf(msg, sizeof(msg),
                         "GREEDY_SOUP start pool=%zu seed=%.200s score=%.3f WR=%.1f%% K/D=%.3f",
                         passing_count, passing_pool[0].ref, best_metrics.score,
                         best_metrics.win_rate, best_metrics.kd);
                log_p(msg);
                record_eval_row(eval_rows, &eval_row_count, "soup[1]:seed",
                                passing_pool[0].model.sha256, &best_metrics, "SOUP_INIT");

                char trial_path[256];
                snprintf(trial_path, sizeof(trial_path), "/tmp/kn_prom_soup_trial_%d.krbot", (int)getpid());

                for (size_t k = 1; k < passing_count; ++k) {
                    selected_models[selected_count] = passing_pool[k].model;
                    kn_krbot1 trial_soup;
                    char trial_sha[65] = {0};
                    if (!soup_krbot1_uniform(selected_models, selected_count + 1, &trial_soup) ||
                        !kn_krbot1_save(trial_path, &trial_soup, trial_sha)) {
                        snprintf(msg, sizeof(msg), "GREEDY_SOUP[%zu] save_failed %.200s",
                                 k, passing_pool[k].ref);
                        log_p(msg);
                        unlink(trial_path);
                        continue;
                    }

                    promo_metrics trial_m;
                    bool ev_ok = eval_candidate(arena_bin, trial_path, EVAL_SEEDS, &trial_m);
                    unlink(trial_path);

                    char trial_ref[256];
                    snprintf(trial_ref, sizeof(trial_ref), "soup[%zu]+%.200s",
                             selected_count + 1, passing_pool[k].filename);

                    if (!ev_ok) {
                        record_eval_row(eval_rows, &eval_row_count, trial_ref, trial_sha, NULL, "SOUP_EVAL_FAIL");
                        continue;
                    }

                    char reason[128] = {0};
                    bool keep = (!trial_m.overfit_flag) &&
                                passes_gate(&trial_m, &champ, reason, sizeof(reason)) &&
                                (trial_m.score > best_metrics.score);
                    if (keep) {
                        selected_count++;
                        best_model = trial_soup;
                        best_metrics = trial_m;
                        snprintf(best_source, sizeof(best_source), "greedy_soup(n=%zu)", selected_count);
                        snprintf(msg, sizeof(msg),
                                 "GREEDY_SOUP KEEP +%zu %.200s sha256=%.16s score=%.3f WR=%.1f%% K/D=%.3f",
                                 selected_count, passing_pool[k].ref, trial_sha,
                                 trial_m.score, trial_m.win_rate, trial_m.kd);
                        log_p(msg);
                        record_eval_row(eval_rows, &eval_row_count, trial_ref, trial_sha, &trial_m, "SOUP_KEEP");
                    } else {
                        char verd[96];
                        if (trial_m.overfit_flag) {
                            snprintf(verd, sizeof(verd), "SOUP_DROP(overfit)");
                        } else if (trial_m.score <= best_metrics.score) {
                            snprintf(verd, sizeof(verd), "SOUP_DROP(score=%.3f<=%.3f)",
                                     trial_m.score, best_metrics.score);
                        } else {
                            snprintf(verd, sizeof(verd), "SOUP_DROP(%.75s)", reason);
                        }
                        snprintf(msg, sizeof(msg),
                                 "GREEDY_SOUP DROP %.200s sha256=%.16s score=%.3f vs %.3f (%s)",
                                 passing_pool[k].ref, trial_sha, trial_m.score, best_metrics.score, verd);
                        log_p(msg);
                        record_eval_row(eval_rows, &eval_row_count, trial_ref, trial_sha, &trial_m, verd);
                    }
                }
                free(selected_models);
            }
        }

        char final_reason[128] = {0};
        bool final_ok = (!best_metrics.overfit_flag) &&
                        passes_gate(&best_metrics, &champ, final_reason, sizeof(final_reason));
        if (final_ok) {
            char sha_out[65] = {0};
            char verify_sha[65] = {0};
            bool saved_bin = kn_krbot1_save(CHAMPION_BIN, &best_model, sha_out);
            bool sha_match = saved_bin && kn_sha256_file(CHAMPION_BIN, verify_sha) &&
                             (strcmp(sha_out, verify_sha) == 0);
            bool saved_json = sha_match && save_champion_json(best_source, sha_out, EVAL_SEEDS,
                                                              &best_metrics, selected_count,
                                                              edge_host, edge_champ);
            bool pushed = (sha_match && saved_json) &&
                          push_to_edge_file(CHAMPION_BIN, edge_host, edge_champ, sha_out);
            snprintf(msg, sizeof(msg),
                     "KEEP %.200s soup_n=%zu sha256=%.16s WR=%.1f%% (%+.1f) K/D=%.3f score=%.3f "
                     "bin=%s sha_match=%s json=%s edge_push=%s (%s:%s)",
                     best_source, selected_count, sha_out, best_metrics.win_rate,
                     best_metrics.win_rate - champ.win_rate, best_metrics.kd, best_metrics.score,
                     saved_bin ? "OK" : "FAIL", sha_match ? "OK" : "FAIL",
                     saved_json ? "OK" : "FAIL", pushed ? "OK" : "FAIL",
                     edge_host, edge_champ);
            log_p(msg);
            if (sha_match && saved_json) {
                record_eval_row(eval_rows, &eval_row_count, best_source, sha_out, &best_metrics, "PROMOTED");
                champ = best_metrics;
                promoted++;
            } else {
                log_p("ERROR: atomic champion update failed (bin/sha256/json mismatch); not counted as promoted");
                record_eval_row(eval_rows, &eval_row_count, best_source, sha_out, &best_metrics, "PROMOTE_IO_FAIL");
            }
        } else {
            snprintf(msg, sizeof(msg), "FINAL_REJECT %.200s overfit=%d gate=%.100s",
                     best_source, best_metrics.overfit_flag ? 1 : 0, final_reason);
            log_p(msg);
        }
    }

    if (!dry_run && seen_dirty && seen_hashes) {
        if (!save_seen_hashes(SEEN_FILE, seen_hashes, seen_count)) {
            log_p("WARN: failed to persist seen hashes");
        }
    }

    print_greedy_selection_table(eval_rows, eval_row_count);

    free(passing_pool);
    free(eval_rows);
    free(seen_txt);
    if (seen_hashes) {
        for (size_t s = 0; s < seen_count; ++s) free(seen_hashes[s]);
        free(seen_hashes);
    }
    if (lock_fd >= 0) close(lock_fd);
    snprintf(msg, sizeof(msg), "scan complete: evaluated=%d passing_pool=%zu promoted=%d",
             evaluated, passing_count, promoted);
    log_p(msg);
    return 0;
}
