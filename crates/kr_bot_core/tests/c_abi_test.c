#include <math.h>
#include <stdio.h>
#include <stdint.h>
#include "kr_bot_core.h"

int main(int argc, char **argv) {
    const char *weights_path = (argc > 1)
        ? argv[1]
        : "/var/tmp/krunk-data/aim_training/run11_combat_mastery/policy_weights.krbot";

    printf("version: %s\n", kr_bot_core_version());

    int rc = kr_bot_core_init();
    if (rc != KR_BOT_OK) {
        fprintf(stderr, "kr_bot_core_init failed: %d\n", rc);
        return 1;
    }

    rc = kr_bot_core_set_profile(KR_BOT_PROFILE_KRUNK_IO);
    if (rc != KR_BOT_OK || kr_bot_core_get_profile() != KR_BOT_PROFILE_KRUNK_IO) {
        fprintf(stderr, "set_profile(krunk_io) failed: %d\n", rc);
        return 1;
    }

    rc = kr_bot_core_load_krbot_file(weights_path);
    if (rc != KR_BOT_OK) {
        fprintf(stderr, "load_krbot_file(%s) failed: %d\n", weights_path, rc);
        kr_bot_core_shutdown();
        return 1;
    }

    float obs[KR_BOT_OBS_DIM];
    for (size_t i = 0; i < KR_BOT_OBS_DIM; i++) {
        obs[i] = sinf((float)i * 0.17f) * 0.5f;
    }

    rc = kr_bot_core_set_features(obs, KR_BOT_OBS_DIM);
    if (rc != KR_BOT_OK) {
        fprintf(stderr, "set_features failed: %d\n", rc);
        kr_bot_core_shutdown();
        return 1;
    }

    KrBotDecision d;
    rc = kr_bot_core_infer(NULL, 0, &d);
    if (rc != KR_BOT_OK) {
        fprintf(stderr, "infer failed: %d\n", rc);
        kr_bot_core_shutdown();
        return 1;
    }

    printf("profile: %u (krunk_io)\n", kr_bot_core_get_profile());
    printf("inference_count: %llu\n", (unsigned long long)kr_bot_core_inference_count());
    printf("decision:\n");
    printf("  yaw_delta   = %.6f\n", d.yaw_delta);
    printf("  pitch_delta = %.6f\n", d.pitch_delta);
    printf("  move_z      = %.6f\n", d.move_z);
    printf("  move_x      = %.6f\n", d.move_x);
    printf("  strafe      = %.6f\n", d.strafe);
    printf("  fire        = %u\n", (unsigned)d.fire);
    printf("  reload      = %u\n", (unsigned)d.reload);
    printf("  jump        = %u\n", (unsigned)d.jump);
    printf("  crouch      = %u\n", (unsigned)d.crouch);
    printf("  sprint      = %u\n", (unsigned)d.sprint);
    printf("  raw[0..5]   = [%.6f, %.6f, %.6f, %.6f, %.6f, %.6f]\n",
           d.raw[0], d.raw[1], d.raw[2], d.raw[3], d.raw[4], d.raw[5]);

    /* Verify profile can switch to krunker_io with the same weights loaded. */
    rc = kr_bot_core_set_profile(KR_BOT_PROFILE_KRUNKER_IO);
    if (rc != KR_BOT_OK || kr_bot_core_get_profile() != KR_BOT_PROFILE_KRUNKER_IO) {
        fprintf(stderr, "set_profile(krunker_io) failed: %d\n", rc);
        kr_bot_core_shutdown();
        return 1;
    }
    printf("profile_switched: %u (krunker_io)\n", kr_bot_core_get_profile());

    kr_bot_core_shutdown();
    return 0;
}
