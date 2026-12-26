#include "kn_game_adapter.h"

#include <math.h>
#include <string.h>

static void copy_cstr(char *dst, size_t dst_cap, const char *src) {
    size_t len;
    if (!dst || dst_cap == 0u) {
        return;
    }
    if (!src) {
        dst[0] = '\0';
        return;
    }
    len = strlen(src);
    if (len >= dst_cap) {
        len = dst_cap - 1u;
    }
    memcpy(dst, src, len);
    dst[len] = '\0';
}

const char *kn_adapter_status_str(int32_t status) {
    switch (status) {
        case KN_ADAPTER_OK:
            return "OK";
        case KN_ADAPTER_ERR_NULL:
            return "ERR_NULL";
        case KN_ADAPTER_ERR_INVALID_ARG:
            return "ERR_INVALID_ARG";
        case KN_ADAPTER_ERR_UNSUPPORTED:
            return "ERR_UNSUPPORTED";
        case KN_ADAPTER_ERR_NOT_READY:
            return "ERR_NOT_READY";
        case KN_ADAPTER_ERR_COOLDOWN:
            return "ERR_COOLDOWN";
        case KN_ADAPTER_ERR_INSUFFICIENT_FUNDS:
            return "ERR_INSUFFICIENT_FUNDS";
        case KN_ADAPTER_ERR_UNAVAILABLE:
            return "ERR_UNAVAILABLE";
        case KN_ADAPTER_ERR_CAPACITY:
            return "ERR_CAPACITY";
        case KN_ADAPTER_ERR_INTERNAL:
            return "ERR_INTERNAL";
        default:
            return "ERR_UNKNOWN";
    }
}

const char *kn_objective_type_str(int32_t objective_type) {
    switch (objective_type) {
        case KN_OBJ_FFA:
            return "FFA";
        case KN_OBJ_TDM:
            return "TDM";
        case KN_OBJ_HARDPOINT:
            return "HARDPOINT";
        case KN_OBJ_CTF:
            return "CTF";
        case KN_OBJ_BOMB:
            return "BOMB";
        case KN_OBJ_HOSTAGE:
            return "HOSTAGE";
        case KN_OBJ_CUSTOM:
            return "CUSTOM";
        default:
            return "UNKNOWN";
    }
}

const char *kn_tool_kind_str(int32_t kind) {
    switch (kind) {
        case TOOL_EQUIP_WEAPON:
            return "TOOL_EQUIP_WEAPON";
        case TOOL_BUY_ITEM:
            return "TOOL_BUY_ITEM";
        case TOOL_USE_UTILITY:
            return "TOOL_USE_UTILITY";
        case TOOL_MENU_ACTION:
            return "TOOL_MENU_ACTION";
        case TOOL_SET_SETTING:
            return "TOOL_SET_SETTING";
        case TOOL_RADIO_CALL:
            return "TOOL_RADIO_CALL";
        default:
            return "TOOL_UNKNOWN";
    }
}

void kn_rule_set_preset_krunker_ffa(kn_rule_set_t *out) {
    if (!out) {
        return;
    }
    memset(out, 0, sizeof(*out));
    out->abi_version = KN_GAME_ADAPTER_ABI_VERSION;
    out->game_id = KN_GAME_KRUNKER;
    out->objective_type = KN_OBJ_FFA;
    out->respawn_allowed = 1;
    out->friendly_fire = 0;
    out->economy_enabled = 0;
    out->round_based = 0;
    out->round_score_us = 0;
    out->round_score_them = 0;
    out->rounds_to_win = 1;
    out->time_left_s = 240.0f;
    out->buy_zone_active = 0;
    out->bomb_state = KN_BOMB_NONE;
    out->movement_model = KN_MOVE_BHOP_SLIDE;
    out->recoil_model = KN_RECOIL_SIMPLE_KICK;
    out->max_players = 8u;
    out->tick_rate_hz = 60.0f;
    out->buy_time_s = 0.0f;
    out->bomb_timer_s = 0.0f;
    out->respawn_delay_s = 1.5f;
    out->round_phase = KN_PHASE_LIVE;
    copy_cstr(out->mode_name, sizeof(out->mode_name), "krunker_ffa");
}

void kn_rule_set_preset_krunker_hardpoint(kn_rule_set_t *out) {
    if (!out) {
        return;
    }
    kn_rule_set_preset_krunker_ffa(out);
    out->objective_type = KN_OBJ_HARDPOINT;
    copy_cstr(out->mode_name, sizeof(out->mode_name), "krunker_hardpoint");
}

void kn_rule_set_preset_cs_bomb(kn_rule_set_t *out) {
    if (!out) {
        return;
    }
    memset(out, 0, sizeof(*out));
    out->abi_version = KN_GAME_ADAPTER_ABI_VERSION;
    out->game_id = KN_GAME_CS15_SOURCE;
    out->objective_type = KN_OBJ_BOMB;
    out->respawn_allowed = 0;
    out->friendly_fire = 1;
    out->economy_enabled = 1;
    out->round_based = 1;
    out->round_score_us = 0;
    out->round_score_them = 0;
    out->rounds_to_win = 13;
    out->time_left_s = 115.0f;
    out->buy_zone_active = 1;
    out->bomb_state = KN_BOMB_CARRIED;
    out->movement_model = KN_MOVE_COUNTER_STRAFE;
    out->recoil_model = KN_RECOIL_SPRAY_PATTERN;
    out->max_players = 10u;
    out->tick_rate_hz = 64.0f;
    out->buy_time_s = 20.0f;
    out->bomb_timer_s = 40.0f;
    out->respawn_delay_s = 0.0f;
    out->round_phase = KN_PHASE_FREEZETIME;
    copy_cstr(out->mode_name, sizeof(out->mode_name), "cs_defusal");
}

void kn_rule_set_preset_cs_hostage(kn_rule_set_t *out) {
    if (!out) {
        return;
    }
    kn_rule_set_preset_cs_bomb(out);
    out->objective_type = KN_OBJ_HOSTAGE;
    out->bomb_state = KN_BOMB_NONE;
    out->bomb_timer_s = 0.0f;
    copy_cstr(out->mode_name, sizeof(out->mode_name), "cs_hostage");
}

int32_t kn_rule_set_validate(const kn_rule_set_t *rules) {
    if (!rules) {
        return KN_ADAPTER_ERR_NULL;
    }
    if (rules->abi_version != KN_GAME_ADAPTER_ABI_VERSION) {
        return KN_ADAPTER_ERR_INVALID_ARG;
    }
    if (rules->objective_type < KN_OBJ_FFA || rules->objective_type > KN_OBJ_CUSTOM) {
        return KN_ADAPTER_ERR_INVALID_ARG;
    }
    if (rules->movement_model < KN_MOVE_BHOP_SLIDE || rules->movement_model > KN_MOVE_STANDARD) {
        return KN_ADAPTER_ERR_INVALID_ARG;
    }
    if (rules->recoil_model < KN_RECOIL_SIMPLE_KICK || rules->recoil_model > KN_RECOIL_NONE) {
        return KN_ADAPTER_ERR_INVALID_ARG;
    }
    if (rules->bomb_state < KN_BOMB_NONE || rules->bomb_state > KN_BOMB_EXPLODED) {
        return KN_ADAPTER_ERR_INVALID_ARG;
    }
    if (rules->round_phase < KN_PHASE_WARMUP || rules->round_phase > KN_PHASE_MATCH_END) {
        return KN_ADAPTER_ERR_INVALID_ARG;
    }
    if (rules->max_players == 0u || rules->max_players > KN_MAX_PLAYERS) {
        return KN_ADAPTER_ERR_INVALID_ARG;
    }
    if (!isfinite(rules->time_left_s) || rules->time_left_s < 0.0f) {
        return KN_ADAPTER_ERR_INVALID_ARG;
    }
    if (!isfinite(rules->tick_rate_hz) || rules->tick_rate_hz <= 0.0f) {
        return KN_ADAPTER_ERR_INVALID_ARG;
    }
    return KN_ADAPTER_OK;
}

int32_t kn_game_adapter_validate(const kn_game_adapter_t *adapter) {
    if (!adapter || !adapter->vtable) {
        return KN_ADAPTER_ERR_NULL;
    }
    if (adapter->vtable->abi_version != KN_GAME_ADAPTER_ABI_VERSION) {
        return KN_ADAPTER_ERR_INVALID_ARG;
    }
    if (!adapter->vtable->poll_frame || !adapter->vtable->submit_motor ||
        !adapter->vtable->exec_tool || !adapter->vtable->raycast ||
        !adapter->vtable->get_rules || !adapter->vtable->list_tools) {
        return KN_ADAPTER_ERR_NULL;
    }
    return KN_ADAPTER_OK;
}

int32_t kn_game_adapter_poll_frame(const kn_game_adapter_t *adapter,
                                   kn_world_frame_t *out_frame) {
    int32_t rc = kn_game_adapter_validate(adapter);
    if (rc != KN_ADAPTER_OK) {
        return rc;
    }
    if (!out_frame) {
        return KN_ADAPTER_ERR_NULL;
    }
    return adapter->vtable->poll_frame(adapter->ctx, out_frame);
}

static float clamp_unit(float v) {
    if (v < -1.0f) return -1.0f;
    if (v > 1.0f) return 1.0f;
    return v;
}

int32_t kn_game_adapter_submit_motor(const kn_game_adapter_t *adapter,
                                     const kn_motor_cmd_t *cmd) {
    int32_t rc = kn_game_adapter_validate(adapter);
    if (rc != KN_ADAPTER_OK) {
        return rc;
    }
    if (!cmd) {
        return KN_ADAPTER_ERR_NULL;
    }
    if (!isfinite(cmd->move_forward) || !isfinite(cmd->move_right) ||
        !isfinite(cmd->move_up) || !isfinite(cmd->yaw_rad) ||
        !isfinite(cmd->pitch_rad)) {
        return KN_ADAPTER_ERR_INVALID_ARG;
    }
    kn_motor_cmd_t clamped = *cmd;
    clamped.move_forward = clamp_unit(clamped.move_forward);
    clamped.move_right = clamp_unit(clamped.move_right);
    clamped.move_up = clamp_unit(clamped.move_up);
    return adapter->vtable->submit_motor(adapter->ctx, &clamped);
}

int32_t kn_game_adapter_exec_tool(const kn_game_adapter_t *adapter,
                                  const kn_tool_call_t *call,
                                  kn_tool_result_t *out_result) {
    int32_t rc = kn_game_adapter_validate(adapter);
    if (rc != KN_ADAPTER_OK) {
        return rc;
    }
    if (!call) {
        return KN_ADAPTER_ERR_NULL;
    }
    return adapter->vtable->exec_tool(adapter->ctx, call, out_result);
}

int32_t kn_game_adapter_raycast(const kn_game_adapter_t *adapter,
                                kn_vec3_t origin,
                                kn_vec3_t end,
                                uint32_t mask,
                                kn_raycast_hit_t *out_hit) {
    int32_t rc = kn_game_adapter_validate(adapter);
    if (rc != KN_ADAPTER_OK) {
        return rc;
    }
    if (!out_hit) {
        return KN_ADAPTER_ERR_NULL;
    }
    if (!isfinite(origin.x) || !isfinite(origin.y) || !isfinite(origin.z) ||
        !isfinite(end.x) || !isfinite(end.y) || !isfinite(end.z)) {
        return KN_ADAPTER_ERR_INVALID_ARG;
    }
    return adapter->vtable->raycast(adapter->ctx, origin, end, mask, out_hit);
}

int32_t kn_game_adapter_get_rules(const kn_game_adapter_t *adapter,
                                  kn_rule_set_t *out_rules) {
    int32_t rc = kn_game_adapter_validate(adapter);
    if (rc != KN_ADAPTER_OK) {
        return rc;
    }
    if (!out_rules) {
        return KN_ADAPTER_ERR_NULL;
    }
    return adapter->vtable->get_rules(adapter->ctx, out_rules);
}

int32_t kn_game_adapter_list_tools(const kn_game_adapter_t *adapter,
                                   kn_tool_spec_t *out_specs,
                                   uint32_t max_specs,
                                   uint32_t *out_count) {
    int32_t rc = kn_game_adapter_validate(adapter);
    if (rc != KN_ADAPTER_OK) {
        return rc;
    }
    if (!out_count || (max_specs > 0u && !out_specs)) {
        return KN_ADAPTER_ERR_NULL;
    }
    return adapter->vtable->list_tools(adapter->ctx, out_specs, max_specs, out_count);
}
