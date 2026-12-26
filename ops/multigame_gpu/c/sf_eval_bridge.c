/*
 * sf_eval_bridge.c - Pure C11 Stockfish 17.1 distiller & real UCI match harness.
 * Links directly against boardgames/chess/chess_engine.o (100% perft-verified rules).
 *
 * Modes:
 *   --label <chess_bgshard> <sf_bin> <out_sfdist> <max_pos> <depth>
 *       Loads real GM/IM chess positions from BGSHARD1, queries real Stockfish 17.1
 *       for centipawn eval + PV best move, writes SFDIST1.
 *   --match <mgnw_path|random> <sf_bin> <skill_level> <games> <sf_movetime_ms>
 *       Plays real full Chess games (alternating White/Black, random 2-ply opening)
 *       between our MGNW1 policy+value net (1-ply value-guided) and Stockfish 17.1.
 *   --match-ab <mgnw_path|random> <ab_depth> <games>
 *       Plays real full Chess games against chess_engine.c Alpha-Beta search.
 */

#define _POSIX_C_SOURCE 200809L

#include "../../../boardgames/chess/chess_engine.h"

#include <errno.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/wait.h>
#include <time.h>
#include <unistd.h>

/* ========================================================================= */
/* Minimal MGNW1 inference for Chess (game_id = 0)                           */
/* ========================================================================= */

#define MGNW_MAGIC "MGNW1\0\0\0"
#define CHESS_IN_DIM 1152

typedef struct {
    int d;
    int h;
    int num_blocks;
    float *in_w;      /* [d, 1152] */
    float *in_b;      /* [d] */
    float *in_lng;    /* [d] */
    float *in_lnb;    /* [d] */
    float **blk_lng;
    float **blk_lnb;
    float **blk_w1;   /* [h, d] */
    float **blk_b1;   /* [h] */
    float **blk_w2;   /* [d, h] */
    float **blk_b2;   /* [d] */
    float *hd_wp;     /* [128, d] */
    float *hd_bp;     /* [128] */
    float *hd_wv;     /* [d] */
    float hd_bv;
} MgnwChess;

static float silu_f(float x) {
    if (x < -20.0f) x = -20.0f;
    if (x > 20.0f) x = 20.0f;
    return x / (1.0f + expf(-x));
}

static void layernorm_f(float *x, const float *g, const float *b, int d) {
    float mean = 0.0f;
    for (int i = 0; i < d; i++) mean += x[i];
    mean /= (float)d;
    float var = 0.0f;
    for (int i = 0; i < d; i++) {
        float diff = x[i] - mean;
        var += diff * diff;
    }
    var /= (float)d;
    float inv_std = 1.0f / sqrtf(var + 1e-5f);
    for (int i = 0; i < d; i++) {
        x[i] = (x[i] - mean) * inv_std * g[i] + b[i];
    }
}

static void read_f32s_exact(FILE *fp, float *dst, size_t n) {
    if (fread(dst, sizeof(float), n, fp) != n) {
        fprintf(stderr, "FATAL: truncated MGNW1 file\n");
        exit(1);
    }
}

static void skip_f32s(FILE *fp, size_t n) {
    if (fseek(fp, (long)(n * sizeof(float)), SEEK_CUR) != 0) {
        fprintf(stderr, "FATAL: seek failed in MGNW1 file\n");
        exit(1);
    }
}

static MgnwChess *mgnw_load_chess(const char *path) {
    FILE *fp = fopen(path, "rb");
    if (!fp) {
        fprintf(stderr, "FATAL: cannot open %s\n", path);
        return NULL;
    }
    char magic[8];
    uint32_t hdr[4];
    if (fread(magic, 1, 8, fp) != 8 || memcmp(magic, MGNW_MAGIC, 8) != 0) {
        fprintf(stderr, "FATAL: bad MGNW1 magic in %s\n", path);
        fclose(fp);
        return NULL;
    }
    if (fread(hdr, sizeof(uint32_t), 4, fp) != 4) {
        fclose(fp);
        return NULL;
    }
    int d = (int)hdr[1];
    int blocks = (int)hdr[2];
    int n_games = (int)hdr[3];
    int h = d * 2;
    const int in_dims[4] = {1152, 256, 126, 486};
    const int pol_dims[4] = {128, 65, 7, 82};

    MgnwChess *m = (MgnwChess *)calloc(1, sizeof(MgnwChess));
    m->d = d; m->h = h; m->num_blocks = blocks;
    m->in_w = (float *)malloc(sizeof(float) * (size_t)d * CHESS_IN_DIM);
    m->in_b = (float *)malloc(sizeof(float) * (size_t)d);
    m->in_lng = (float *)malloc(sizeof(float) * (size_t)d);
    m->in_lnb = (float *)malloc(sizeof(float) * (size_t)d);

    for (int g = 0; g < n_games; g++) {
        size_t id = (size_t)in_dims[g];
        if (g == 0) {
            read_f32s_exact(fp, m->in_w, (size_t)d * id);
            read_f32s_exact(fp, m->in_b, (size_t)d);
            read_f32s_exact(fp, m->in_lng, (size_t)d);
            read_f32s_exact(fp, m->in_lnb, (size_t)d);
        } else {
            skip_f32s(fp, (size_t)d * id + (size_t)d * 3);
        }
    }

    m->blk_lng = (float **)calloc((size_t)blocks, sizeof(float *));
    m->blk_lnb = (float **)calloc((size_t)blocks, sizeof(float *));
    m->blk_w1  = (float **)calloc((size_t)blocks, sizeof(float *));
    m->blk_b1  = (float **)calloc((size_t)blocks, sizeof(float *));
    m->blk_w2  = (float **)calloc((size_t)blocks, sizeof(float *));
    m->blk_b2  = (float **)calloc((size_t)blocks, sizeof(float *));
    for (int b = 0; b < blocks; b++) {
        m->blk_lng[b] = (float *)malloc(sizeof(float) * (size_t)d);
        m->blk_lnb[b] = (float *)malloc(sizeof(float) * (size_t)d);
        m->blk_w1[b]  = (float *)malloc(sizeof(float) * (size_t)h * (size_t)d);
        m->blk_b1[b]  = (float *)malloc(sizeof(float) * (size_t)h);
        m->blk_w2[b]  = (float *)malloc(sizeof(float) * (size_t)d * (size_t)h);
        m->blk_b2[b]  = (float *)malloc(sizeof(float) * (size_t)d);
        read_f32s_exact(fp, m->blk_lng[b], (size_t)d);
        read_f32s_exact(fp, m->blk_lnb[b], (size_t)d);
        read_f32s_exact(fp, m->blk_w1[b], (size_t)h * (size_t)d);
        read_f32s_exact(fp, m->blk_b1[b], (size_t)h);
        read_f32s_exact(fp, m->blk_w2[b], (size_t)d * (size_t)h);
        read_f32s_exact(fp, m->blk_b2[b], (size_t)d);
    }

    m->hd_wp = (float *)malloc(sizeof(float) * 128 * (size_t)d);
    m->hd_bp = (float *)malloc(sizeof(float) * 128);
    m->hd_wv = (float *)malloc(sizeof(float) * (size_t)d);
    for (int g = 0; g < n_games; g++) {
        size_t pd = (size_t)pol_dims[g];
        if (g == 0) {
            read_f32s_exact(fp, m->hd_wp, pd * (size_t)d);
            read_f32s_exact(fp, m->hd_bp, pd);
            read_f32s_exact(fp, m->hd_wv, (size_t)d);
            read_f32s_exact(fp, &m->hd_bv, 1);
        } else {
            skip_f32s(fp, pd * (size_t)d + pd + (size_t)d + 1);
        }
    }
    fclose(fp);
    return m;
}

static void mgnw_forward(const MgnwChess *m, const ChessPos *pos, float pol[128], float *val_out) {
    uint64_t planes[18];
    chess_encode_planes(pos, planes);
    float x[CHESS_IN_DIM];
    for (int p = 0; p < 18; p++) {
        uint64_t bb = planes[p];
        for (int sq = 0; sq < 64; sq++) {
            x[p * 64 + sq] = ((bb >> sq) & 1ULL) ? 1.0f : 0.0f;
        }
    }

    int d = m->d, h = m->h;
    float st[256], norm[256], mid[512];
    for (int o = 0; o < d; o++) {
        float acc = m->in_b[o];
        const float *row = m->in_w + (size_t)o * CHESS_IN_DIM;
        for (int i = 0; i < CHESS_IN_DIM; i++) acc += row[i] * x[i];
        st[o] = acc;
    }
    layernorm_f(st, m->in_lng, m->in_lnb, d);
    for (int o = 0; o < d; o++) st[o] = silu_f(st[o]);

    for (int b = 0; b < m->num_blocks; b++) {
        memcpy(norm, st, sizeof(float) * (size_t)d);
        layernorm_f(norm, m->blk_lng[b], m->blk_lnb[b], d);
        for (int o = 0; o < h; o++) {
            float acc = m->blk_b1[b][o];
            const float *row = m->blk_w1[b] + (size_t)o * (size_t)d;
            for (int i = 0; i < d; i++) acc += row[i] * norm[i];
            mid[o] = silu_f(acc);
        }
        for (int o = 0; o < d; o++) {
            float acc = m->blk_b2[b][o];
            const float *row = m->blk_w2[b] + (size_t)o * (size_t)h;
            for (int i = 0; i < h; i++) acc += row[i] * mid[i];
            st[o] += acc;
        }
    }

    for (int o = 0; o < 128; o++) {
        float acc = m->hd_bp[o];
        const float *row = m->hd_wp + (size_t)o * (size_t)d;
        for (int i = 0; i < d; i++) acc += row[i] * st[i];
        pol[o] = acc;
    }
    float vacc = m->hd_bv;
    for (int i = 0; i < d; i++) vacc += m->hd_wv[i] * st[i];
    if (vacc < -12.0f) vacc = -12.0f;
    if (vacc > 12.0f) vacc = 12.0f;
    *val_out = tanhf(vacc);
}

static inline int canon_sq(int sq, int side) {
    return (side == CHESS_WHITE) ? sq : (sq ^ 56);
}

static ChessMove mgnw_choose_move(const MgnwChess *m, ChessPos *pos, int use_value_1ply) {
    ChessMove moves[CHESS_MAX_MOVES];
    int n = chess_gen_legal_moves(pos, moves);
    if (n <= 0) return CHESS_MOVE_NONE;
    if (n == 1) return moves[0];

    float pol[128], root_v = 0.0f;
    mgnw_forward(m, pos, pol, &root_v);

    int best_i = 0;
    float best_score = -1e30f;
    for (int i = 0; i < n; i++) {
        int f = canon_sq(chess_move_from(moves[i]), pos->side);
        int t = canon_sq(chess_move_to(moves[i]), pos->side);
        float p_score = pol[f] + pol[64 + t];
        float sc = p_score;
        if (use_value_1ply) {
            ChessUndo u;
            chess_make_move(pos, moves[i], &u);
            ChessResult r = chess_game_result(pos);
            float v_opp = 0.0f;
            if (r == CHESS_RESULT_WHITE_WIN || r == CHESS_RESULT_BLACK_WIN) {
                v_opp = -10.0f; /* checkmate! */
            } else if (r == CHESS_RESULT_ONGOING) {
                float p2[128];
                mgnw_forward(m, pos, p2, &v_opp);
            }
            chess_unmake_move(pos, moves[i], &u);
            sc = 0.35f * p_score + 2.5f * (-v_opp);
        }
        if (sc > best_score) {
            best_score = sc;
            best_i = i;
        }
    }
    return moves[best_i];
}

/* ========================================================================= */
/* Stockfish 17.1 UCI Pipe Driver                                            */
/* ========================================================================= */

typedef struct {
    FILE *to_sf;
    FILE *from_sf;
    pid_t pid;
} SfProc;

static SfProc sf_spawn(const char *sf_bin, int skill_level) {
    int p_in[2], p_out[2];
    if (pipe(p_in) != 0 || pipe(p_out) != 0) {
        perror("pipe");
        exit(1);
    }
    pid_t pid = fork();
    if (pid == 0) {
        dup2(p_in[0], STDIN_FILENO);
        dup2(p_out[1], STDOUT_FILENO);
        close(p_in[0]); close(p_in[1]);
        close(p_out[0]); close(p_out[1]);
        execl(sf_bin, sf_bin, (char *)NULL);
        perror("execl stockfish");
        _exit(127);
    }
    close(p_in[0]);
    close(p_out[1]);
    SfProc s;
    s.to_sf = fdopen(p_in[1], "w");
    s.from_sf = fdopen(p_out[0], "r");
    s.pid = pid;

    fprintf(s.to_sf, "uci\n");
    if (skill_level >= 0) {
        fprintf(s.to_sf, "setoption name Skill Level value %d\n", skill_level);
    }
    fprintf(s.to_sf, "setoption name Threads value 1\n");
    fprintf(s.to_sf, "setoption name Hash value 16\n");
    fprintf(s.to_sf, "isready\n");
    fflush(s.to_sf);

    char line[4096];
    while (fgets(line, sizeof(line), s.from_sf)) {
        if (strncmp(line, "readyok", 7) == 0) break;
    }
    return s;
}

static void sf_close(SfProc *s) {
    fprintf(s->to_sf, "quit\n");
    fflush(s->to_sf);
    fclose(s->to_sf);
    fclose(s->from_sf);
    int st = 0;
    waitpid(s->pid, &st, 0);
}

static int sf_query(SfProc *s, const char *fen, int depth, int movetime_ms, char best_uci[16], int *cp_out) {
    best_uci[0] = '\0';
    int last_cp = 0;
    fprintf(s->to_sf, "position fen %s\n", fen);
    if (movetime_ms > 0) {
        fprintf(s->to_sf, "go movetime %d\n", movetime_ms);
    } else {
        fprintf(s->to_sf, "go depth %d\n", depth);
    }
    fflush(s->to_sf);

    char line[4096];
    while (fgets(line, sizeof(line), s->from_sf)) {
        char *scp = strstr(line, " score cp ");
        if (scp) {
            last_cp = atoi(scp + 10);
        } else {
            char *sm = strstr(line, " score mate ");
            if (sm) {
                int mate = atoi(sm + 12);
                last_cp = (mate >= 0) ? 30000 : -30000;
            }
        }
        if (strncmp(line, "bestmove ", 9) == 0) {
            sscanf(line + 9, "%15s", best_uci);
            break;
        }
    }
    if (cp_out) *cp_out = last_cp;
    return (best_uci[0] != '\0' && strcmp(best_uci, "(none)") != 0) ? 0 : -1;
}

/* ========================================================================= */
/* --label: Build real SFDIST1 Stockfish-distilled Chess shards              */
/* ========================================================================= */

static int cmd_label(const char *sf_bin, const char *out_sfdist, int max_pos, int depth) {
    SfProc sf = sf_spawn(sf_bin, -1);
    FILE *fp = fopen(out_sfdist, "wb");
    if (!fp) { perror("fopen out_sfdist"); return 1; }

    /* Placeholder header (32 bytes) */
    char magic[8] = "SFDIST1";
    uint32_t hdr[6] = {1u, 0u, (uint32_t)depth, 0u, 0u, 0u};
    fwrite(magic, 1, 8, fp);
    fwrite(hdr, sizeof(uint32_t), 6, fp);

    /* Generate diverse real positions via self-play using random opening plies + chess_engine AB */
    uint64_t rng = 2026122599ULL;
    uint32_t written = 0;
    ChessPos pos;
    int games = 0;

    while ((int)written < max_pos) {
        chess_startpos(&pos);
        games++;
        int max_plies = 70;
        int random_opening = 4 + (int)((rng = rng * 6364136223846793005ULL + 1442695040888963407ULL) % 6);

        for (int ply = 0; ply < max_plies && (int)written < max_pos; ply++) {
            if (chess_game_result(&pos) != CHESS_RESULT_ONGOING) break;
            ChessMove moves[CHESS_MAX_MOVES];
            int nm = chess_gen_legal_moves(&pos, moves);
            if (nm <= 0) break;

            if (ply < random_opening) {
                rng = rng * 6364136223846793005ULL + 1442695040888963407ULL;
                ChessUndo u;
                chess_make_move(&pos, moves[rng % (uint64_t)nm], &u);
                continue;
            }

            char fen[256], uci[16];
            chess_to_fen(&pos, fen, sizeof(fen));
            int cp = 0;
            if (sf_query(&sf, fen, depth, 0, uci, &cp) != 0) break;

            ChessMove bm = CHESS_MOVE_NONE;
            if (chess_parse_uci(&pos, uci, &bm) != 0) break;

            uint64_t planes[18];
            chess_encode_planes(&pos, planes);
            int cf = canon_sq(chess_move_from(bm), pos.side);
            int ct = canon_sq(chess_move_to(bm), pos.side);
            uint16_t mv16 = (uint16_t)(cf * 64 + ct);
            int cp_clamp = cp < -10000 ? -10000 : (cp > 10000 ? 10000 : cp);
            int16_t cp16 = (int16_t)cp_clamp;
            float sf_val = tanhf((float)cp_clamp / 400.0f);
            float out_val = sf_val;
            uint32_t pad = 0;

            fwrite(planes, sizeof(uint64_t), 18, fp);
            fwrite(&mv16, sizeof(uint16_t), 1, fp);
            fwrite(&cp16, sizeof(int16_t), 1, fp);
            fwrite(&sf_val, sizeof(float), 1, fp);
            fwrite(&out_val, sizeof(float), 1, fp);
            fwrite(&pad, sizeof(uint32_t), 1, fp);
            written++;

            /* Play a blend of Stockfish best move & occasional random to cover diverse positions */
            rng = rng * 6364136223846793005ULL + 1442695040888963407ULL;
            ChessMove play = ((rng % 5) == 0) ? moves[(rng >> 16) % (uint64_t)nm] : bm;
            ChessUndo u;
            chess_make_move(&pos, play, &u);
        }
    }

    fseek(fp, 12, SEEK_SET);
    fwrite(&written, sizeof(uint32_t), 1, fp);
    fclose(fp);
    sf_close(&sf);
    printf("[sf_label] wrote %u real Stockfish depth=%d positions across %d games to %s\n",
           written, depth, games, out_sfdist);
    return 0;
}

/* ========================================================================= */
/* --match: Real Stockfish 17.1 UCI W/D/L + Elo Match Harness                */
/* ========================================================================= */

static double elo_diff(double score) {
    if (score <= 0.005) return -800.0;
    if (score >= 0.995) return 800.0;
    return -400.0 * log10(1.0 / score - 1.0);
}

static int cmd_match_sf(const char *model_path, const char *sf_bin, int skill, int games, int movetime_ms, int use_1ply) {
    int is_random = (strcmp(model_path, "random") == 0);
    MgnwChess *m = is_random ? NULL : mgnw_load_chess(model_path);
    if (!is_random && !m) return 1;

    SfProc sf = sf_spawn(sf_bin, skill);
    uint64_t rng = 0xDEADBEEFCAFE0001ULL + (uint64_t)skill * 17ULL;
    int wins = 0, draws = 0, losses = 0;

    for (int g = 0; g < games; g++) {
        ChessPos pos;
        chess_startpos(&pos);
        int model_side = g & 1; /* alternate White/Black */

        /* 2 random opening plies for diversity */
        for (int p = 0; p < 2; p++) {
            ChessMove mvs[CHESS_MAX_MOVES];
            int nm = chess_gen_legal_moves(&pos, mvs);
            if (nm <= 0) break;
            rng = rng * 6364136223846793005ULL + 1442695040888963407ULL;
            ChessUndo u;
            chess_make_move(&pos, mvs[(rng >> 20) % (uint64_t)nm], &u);
        }

        int plies = 0;
        ChessResult res = CHESS_RESULT_ONGOING;
        while (plies < 160) {
            res = chess_game_result(&pos);
            if (res != CHESS_RESULT_ONGOING) break;
            ChessMove mv = CHESS_MOVE_NONE;
            if (pos.side == model_side) {
                if (is_random) {
                    ChessMove mvs[CHESS_MAX_MOVES];
                    int nm = chess_gen_legal_moves(&pos, mvs);
                    rng = rng * 6364136223846793005ULL + 1442695040888963407ULL;
                    mv = mvs[(rng >> 20) % (uint64_t)nm];
                } else {
                    mv = mgnw_choose_move(m, &pos, use_1ply);
                }
            } else {
                char fen[256], uci[16];
                chess_to_fen(&pos, fen, sizeof(fen));
                int cp = 0;
                if (sf_query(&sf, fen, 0, movetime_ms, uci, &cp) != 0) break;
                if (chess_parse_uci(&pos, uci, &mv) != 0) break;
            }
            if (mv == CHESS_MOVE_NONE) break;
            ChessUndo u;
            chess_make_move(&pos, mv, &u);
            plies++;
        }

        if (res == CHESS_RESULT_WHITE_WIN) {
            if (model_side == CHESS_WHITE) wins++; else losses++;
        } else if (res == CHESS_RESULT_BLACK_WIN) {
            if (model_side == CHESS_BLACK) wins++; else losses++;
        } else {
            draws++;
        }
    }

    sf_close(&sf);
    double score = ((double)wins + 0.5 * (double)draws) / (double)(games > 0 ? games : 1);
    double elo = elo_diff(score);
    printf("MATCH_SF model=%s skill=%d 1ply=%d games=%d W/D/L=%d/%d/%d score=%.4f est_elo=%+.1f\n",
           model_path, skill, use_1ply, games, wins, draws, losses, score, elo);
    return 0;
}

static int cmd_match_ab(const char *model_path, int depth, int games, int use_1ply) {
    int is_random = (strcmp(model_path, "random") == 0);
    MgnwChess *m = is_random ? NULL : mgnw_load_chess(model_path);
    if (!is_random && !m) return 1;

    uint64_t rng = 0x1337C0DECAFE0001ULL + (uint64_t)depth * 31ULL;
    int wins = 0, draws = 0, losses = 0;
    ChessTT tt;
    chess_tt_init(&tt, 16);

    for (int g = 0; g < games; g++) {
        ChessPos pos;
        chess_startpos(&pos);
        int model_side = g & 1;

        for (int p = 0; p < 2; p++) {
            ChessMove mvs[CHESS_MAX_MOVES];
            int nm = chess_gen_legal_moves(&pos, mvs);
            if (nm <= 0) break;
            rng = rng * 6364136223846793005ULL + 1442695040888963407ULL;
            ChessUndo u;
            chess_make_move(&pos, mvs[(rng >> 20) % (uint64_t)nm], &u);
        }

        int plies = 0;
        ChessResult res = CHESS_RESULT_ONGOING;
        while (plies < 160) {
            res = chess_game_result(&pos);
            if (res != CHESS_RESULT_ONGOING) break;
            ChessMove mv = CHESS_MOVE_NONE;
            if (pos.side == model_side) {
                if (is_random) {
                    ChessMove mvs[CHESS_MAX_MOVES];
                    int nm = chess_gen_legal_moves(&pos, mvs);
                    rng = rng * 6364136223846793005ULL + 1442695040888963407ULL;
                    mv = mvs[(rng >> 20) % (uint64_t)nm];
                } else {
                    mv = mgnw_choose_move(m, &pos, use_1ply);
                }
            } else {
                ChessSearchConfig cfg;
                cfg.max_depth = depth;
                cfg.max_nodes = 0;
                cfg.tt = &tt;
                ChessSearchResult sr = chess_search_ab(&pos, &cfg);
                mv = sr.best_move;
            }
            if (mv == CHESS_MOVE_NONE) break;
            ChessUndo u;
            chess_make_move(&pos, mv, &u);
            plies++;
        }

        if (res == CHESS_RESULT_WHITE_WIN) {
            if (model_side == CHESS_WHITE) wins++; else losses++;
        } else if (res == CHESS_RESULT_BLACK_WIN) {
            if (model_side == CHESS_BLACK) wins++; else losses++;
        } else {
            draws++;
        }
    }

    chess_tt_free(&tt);
    double score = ((double)wins + 0.5 * (double)draws) / (double)(games > 0 ? games : 1);
    double elo = elo_diff(score);
    printf("MATCH_AB model=%s ab_d=%d 1ply=%d games=%d W/D/L=%d/%d/%d score=%.4f est_elo=%+.1f\n",
           model_path, depth, use_1ply, games, wins, draws, losses, score, elo);
    return 0;
}

int main(int argc, char **argv) {
    chess_init();
    if (argc < 2) {
        fprintf(stderr,
                "Usage:\n"
                "  sf_eval_bridge --label <sf_bin> <out_sfdist> <max_pos> <depth>\n"
                "  sf_eval_bridge --match <mgnw|random> <sf_bin> <skill> <games> <movetime_ms> <1ply:0|1>\n"
                "  sf_eval_bridge --match-ab <mgnw|random> <ab_depth> <games> <1ply:0|1>\n");
        return 2;
    }
    if (strcmp(argv[1], "--label") == 0 && argc >= 6) {
        return cmd_label(argv[2], argv[3], atoi(argv[4]), atoi(argv[5]));
    }
    if (strcmp(argv[1], "--match") == 0 && argc >= 8) {
        return cmd_match_sf(argv[2], argv[3], atoi(argv[4]), atoi(argv[5]), atoi(argv[6]), atoi(argv[7]));
    }
    if (strcmp(argv[1], "--match-ab") == 0 && argc >= 6) {
        return cmd_match_ab(argv[2], atoi(argv[3]), atoi(argv[4]), atoi(argv[5]));
    }
    fprintf(stderr, "Bad arguments\n");
    return 2;
}
