/*
 * quota_budget.c - Pure C11 Colab compute-unit budget governor.
 *
 * Reads KRUNKBOTS_QUOTA_BUDGET (CU allowed for session, 0 = unlimited),
 * KRUNKBOTS_CU_PER_HR (override CU/hr), and KRUNKBOTS_QUOTA_RESERVE_CU.
 * Exits 0 if another round fits within budget, 10 if budget is exhausted.
 *
 * Build: gcc -O2 -std=c11 -Wall -Wextra -o quota_budget quota_budget.c
 * Usage:
 *   ./quota_budget check --gpu T4 --elapsed-sec 180 --last-round-sec 45 --epochs 48
 *
 * Plain ASCII only.
 */

#include <errno.h>
#include <limits.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int parse_nonneg_double(const char *s, double *out) {
    if (!s || !s[0]) return -1;
    errno = 0;
    char *end = NULL;
    double v = strtod(s, &end);
    if (end == s || *end != '\0' || errno == ERANGE || !isfinite(v) || v < 0.0) {
        return -1;
    }
    *out = v;
    return 0;
}

static int parse_nonneg_int(const char *s, int *out) {
    if (!s || !s[0]) return -1;
    errno = 0;
    char *end = NULL;
    long v = strtol(s, &end, 10);
    if (end == s || *end != '\0' || errno == ERANGE || v < 0 || v > INT_MAX) {
        return -1;
    }
    *out = (int)v;
    return 0;
}

static double default_cu_per_hr(const char *gpu) {
    if (!gpu) return 2.0;
    if (strstr(gpu, "H100") || strstr(gpu, "h100")) return 15.00;
    if (strstr(gpu, "A100") || strstr(gpu, "a100")) return 11.77;
    if (strstr(gpu, "L4")   || strstr(gpu, "l4"))   return 4.82;
    if (strstr(gpu, "T4")   || strstr(gpu, "t4"))   return 1.32;
    return 1.32;
}

int main(int argc, char **argv) {
    const char *gpu = "T4";
    double elapsed_sec = 0.0;
    double last_round_sec = 0.0;
    int epochs = 0;
    int argi = 1;

    if (argc >= 2 && argv[1][0] != '-') {
        if (strcmp(argv[1], "check") != 0) {
            fprintf(stderr, "ERROR: unknown subcommand '%s' (expected 'check')\n", argv[1]);
            return 2;
        }
        argi = 2;
    }

    for (int i = argi; i < argc; i++) {
        if (strcmp(argv[i], "--gpu") == 0 && i + 1 < argc) {
            gpu = argv[++i];
        } else if (strcmp(argv[i], "--elapsed-sec") == 0 && i + 1 < argc) {
            if (parse_nonneg_double(argv[++i], &elapsed_sec) != 0) {
                fprintf(stderr, "ERROR: invalid --elapsed-sec '%s'\n", argv[i]);
                return 2;
            }
        } else if (strcmp(argv[i], "--last-round-sec") == 0 && i + 1 < argc) {
            if (parse_nonneg_double(argv[++i], &last_round_sec) != 0) {
                fprintf(stderr, "ERROR: invalid --last-round-sec '%s'\n", argv[i]);
                return 2;
            }
        } else if (strcmp(argv[i], "--epochs") == 0 && i + 1 < argc) {
            if (parse_nonneg_int(argv[++i], &epochs) != 0) {
                fprintf(stderr, "ERROR: invalid --epochs '%s'\n", argv[i]);
                return 2;
            }
        } else {
            fprintf(stderr, "ERROR: unknown or incomplete option '%s'\n", argv[i]);
            return 2;
        }
    }

    const char *env_budget = getenv("KRUNKBOTS_QUOTA_BUDGET");
    const char *env_rate = getenv("KRUNKBOTS_CU_PER_HR");
    const char *env_res = getenv("KRUNKBOTS_QUOTA_RESERVE_CU");

    double budget = 0.0;
    if (env_budget && env_budget[0]) {
        if (parse_nonneg_double(env_budget, &budget) != 0) {
            fprintf(stderr, "ERROR: invalid KRUNKBOTS_QUOTA_BUDGET='%s'\n", env_budget);
            return 2;
        }
    }

    double rate = default_cu_per_hr(gpu);
    if (env_rate && env_rate[0]) {
        if (parse_nonneg_double(env_rate, &rate) != 0) {
            fprintf(stderr, "ERROR: invalid KRUNKBOTS_CU_PER_HR='%s'\n", env_rate);
            return 2;
        }
    }

    double reserve = 0.05;
    if (env_res && env_res[0]) {
        if (parse_nonneg_double(env_res, &reserve) != 0) {
            fprintf(stderr, "ERROR: invalid KRUNKBOTS_QUOTA_RESERVE_CU='%s'\n", env_res);
            return 2;
        }
    }

    double cu_spent = (elapsed_sec / 3600.0) * rate;
    double cu_round = (last_round_sec / 3600.0) * rate;
    double ep_per_cu = (cu_round > 1e-9) ? ((double)epochs / cu_round) : 0.0;

    if (budget <= 0.0) {
        printf("[quota] gpu=%s rate=%.2fCU/hr cu_round=%.5f cu_spent=%.5f/inf ep_per_cu=%.1f status=ok\n",
               gpu, rate, cu_round, cu_spent, ep_per_cu);
        return 0;
    }

    double rem = budget - cu_spent;
    if (rem < 0.0) rem = 0.0;
    double needed = (cu_round > reserve) ? cu_round : reserve;

    if (rem <= needed) {
        printf("[quota] gpu=%s rate=%.2fCU/hr cu_round=%.5f cu_spent=%.5f/%.4f rem=%.5f needed=%.5f ep_per_cu=%.1f status=stop_budget\n",
               gpu, rate, cu_round, cu_spent, budget, rem, needed, ep_per_cu);
        return 10;
    }

    printf("[quota] gpu=%s rate=%.2fCU/hr cu_round=%.5f cu_spent=%.5f/%.4f rem=%.5f ep_per_cu=%.1f status=ok\n",
           gpu, rate, cu_round, cu_spent, budget, rem, ep_per_cu);
    return 0;
}
