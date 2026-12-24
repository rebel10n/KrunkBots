#ifndef KR_BOT_CORE_H
#define KR_BOT_CORE_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define KR_BOT_OBS_DIM 48
#define KR_BOT_H1_DIM  128
#define KR_BOT_H2_DIM  64
#define KR_BOT_ACT_DIM 14
#define KR_BOT_KRBOT1_BYTES 61776

#define KR_BOT_OK              0
#define KR_BOT_ERR_NULL       -1
#define KR_BOT_ERR_NOT_INIT   -2
#define KR_BOT_ERR_INVALID_ARG -3
#define KR_BOT_ERR_IO         -4
#define KR_BOT_ERR_FORMAT     -5
#define KR_BOT_ERR_NO_WEIGHTS -6

#define KR_BOT_PROFILE_UNKNOWN    0u
#define KR_BOT_PROFILE_KRUNK_IO   1u
#define KR_BOT_PROFILE_KRUNKER_IO 2u

typedef struct {
    float yaw_delta;
    float pitch_delta;
    float move_z;
    float move_x;
    float strafe;
    uint8_t fire;
    uint8_t reload;
    uint8_t jump;
    uint8_t crouch;
    uint8_t sprint;
    uint8_t _pad[3];
    float raw[KR_BOT_ACT_DIM];
} KrBotDecision;

const char *kr_bot_core_version(void);
int kr_bot_core_init(void);
void kr_bot_core_shutdown(void);

int kr_bot_core_set_profile(uint32_t profile_id);
uint32_t kr_bot_core_get_profile(void);

int kr_bot_core_load_krbot_file(const char *path);
int kr_bot_core_load_krbot_bytes(const uint8_t *data, size_t len);

int kr_bot_core_set_features(const float *features, size_t len);
int kr_bot_core_infer(const float *features, size_t len, KrBotDecision *out_decision);
int kr_bot_core_infer_raw(const float *features, size_t len, float *out_raw, size_t out_len);

uint64_t kr_bot_core_inference_count(void);
void kr_bot_core_reset_inference_count(void);

#ifdef __cplusplus
}
#endif

#endif /* KR_BOT_CORE_H */
