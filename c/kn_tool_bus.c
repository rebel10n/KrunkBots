#include "kn_tool_bus.h"

#include <math.h>
#include <stdio.h>
#include <string.h>

static void set_result(kn_tool_result_t *out, int32_t status, int32_t cost_charged,
                       float cooldown_applied_s, const char *msg) {
    size_t len;
    if (!out) {
        return;
    }
    memset(out, 0, sizeof(*out));
    out->status = status;
    out->cost_charged = cost_charged;
    out->cooldown_applied_s = cooldown_applied_s;
    if (msg) {
        len = strlen(msg);
        if (len >= sizeof(out->message)) {
            len = sizeof(out->message) - 1u;
        }
        memcpy(out->message, msg, len);
        out->message[len] = '\0';
    }
}

void kn_tool_bus_init(kn_tool_bus_t *bus) {
    uint32_t i;
    if (!bus) {
        return;
    }
    memset(bus, 0, sizeof(*bus));
    for (i = 0u; i < KN_TOOL_BUS_MAX_TOOLS; ++i) {
        bus->slots[i].last_used_s = -1.0;
    }
}

void kn_tool_bus_reset_cooldowns(kn_tool_bus_t *bus) {
    uint32_t i;
    if (!bus) {
        return;
    }
    for (i = 0u; i < KN_TOOL_BUS_MAX_TOOLS; ++i) {
        bus->slots[i].last_used_s = -1.0;
    }
}

void kn_tool_bus_ctx_from_frame(const kn_world_frame_t *frame,
                                kn_tool_bus_ctx_t *out_ctx) {
    int32_t alive = 0;
    if (!out_ctx) {
        return;
    }
    memset(out_ctx, 0, sizeof(*out_ctx));
    out_ctx->allow_mask = KN_TOOL_MASK_ALL;
    if (!frame) {
        return;
    }
    if (frame->self_index >= 0 && (uint32_t)frame->self_index < frame->player_count &&
        (uint32_t)frame->self_index < KN_MAX_PLAYERS) {
        alive = frame->players[frame->self_index].alive ? 1 : 0;
    }
    out_ctx->now_s = frame->timestamp_s;
    out_ctx->alive = alive;
    out_ctx->in_buy_zone = (frame->self_in_buy_zone && frame->rules.buy_zone_active) ? 1 : 0;
    out_ctx->economy_enabled = frame->rules.economy_enabled ? 1 : 0;
    out_ctx->money = frame->self_money;
    out_ctx->allow_mask = frame->available_tools_mask;
}

int32_t kn_tool_bus_register(kn_tool_bus_t *bus,
                             const kn_tool_spec_t *spec,
                             kn_tool_handler_fn handler,
                             void *user_ctx) {
    kn_tool_slot_t *slot;
    uint64_t bit;
    if (!bus || !spec || !handler) {
        return KN_ADAPTER_ERR_NULL;
    }
    if (spec->tool_id >= KN_TOOL_BUS_MAX_TOOLS) {
        return KN_ADAPTER_ERR_INVALID_ARG;
    }
    if (spec->kind < TOOL_EQUIP_WEAPON || spec->kind > TOOL_RADIO_CALL) {
        return KN_ADAPTER_ERR_INVALID_ARG;
    }
    if (spec->param_type < KN_PARAM_NONE || spec->param_type > KN_PARAM_VEC3) {
        return KN_ADAPTER_ERR_INVALID_ARG;
    }
    if (spec->name[0] == '\0') {
        return KN_ADAPTER_ERR_INVALID_ARG;
    }
    if (spec->cost < 0 || !isfinite(spec->cooldown_s) || spec->cooldown_s < 0.0f) {
        return KN_ADAPTER_ERR_INVALID_ARG;
    }

    slot = &bus->slots[spec->tool_id];
    bit = ((uint64_t)1u) << spec->tool_id;
    if (!slot->registered) {
        bus->count++;
    }
    slot->spec = *spec;
    slot->spec.name[KN_TOOL_NAME_LEN - 1u] = '\0';
    slot->spec.description[KN_TOOL_DESC_LEN - 1u] = '\0';
    slot->handler = handler;
    slot->user_ctx = user_ctx;
    slot->registered = 1;
    slot->enabled = 1;
    slot->last_used_s = -1.0;
    slot->exec_count = 0u;

    bus->registered_mask |= bit;
    bus->enabled_mask |= bit;
    return KN_ADAPTER_OK;
}

int32_t kn_tool_bus_set_enabled(kn_tool_bus_t *bus,
                                uint32_t tool_id,
                                int32_t enabled) {
    uint64_t bit;
    if (!bus) {
        return KN_ADAPTER_ERR_NULL;
    }
    if (tool_id >= KN_TOOL_BUS_MAX_TOOLS) {
        return KN_ADAPTER_ERR_INVALID_ARG;
    }
    if (!bus->slots[tool_id].registered) {
        return KN_ADAPTER_ERR_UNAVAILABLE;
    }
    bit = ((uint64_t)1u) << tool_id;
    bus->slots[tool_id].enabled = enabled ? 1 : 0;
    if (enabled) {
        bus->enabled_mask |= bit;
    } else {
        bus->enabled_mask &= ~bit;
    }
    return KN_ADAPTER_OK;
}

const kn_tool_spec_t *kn_tool_bus_find_by_id(const kn_tool_bus_t *bus,
                                             uint32_t tool_id) {
    if (!bus || tool_id >= KN_TOOL_BUS_MAX_TOOLS) {
        return NULL;
    }
    if (!bus->slots[tool_id].registered) {
        return NULL;
    }
    return &bus->slots[tool_id].spec;
}

const kn_tool_spec_t *kn_tool_bus_find_by_name(const kn_tool_bus_t *bus,
                                               const char *name) {
    uint32_t i;
    if (!bus || !name || name[0] == '\0') {
        return NULL;
    }
    for (i = 0u; i < KN_TOOL_BUS_MAX_TOOLS; ++i) {
        if (bus->slots[i].registered && strcmp(bus->slots[i].spec.name, name) == 0) {
            return &bus->slots[i].spec;
        }
    }
    return NULL;
}

uint32_t kn_tool_bus_list(const kn_tool_bus_t *bus,
                          kn_tool_spec_t *out_specs,
                          uint32_t max_specs) {
    uint32_t i;
    uint32_t written = 0u;
    if (!bus) {
        return 0u;
    }
    for (i = 0u; i < KN_TOOL_BUS_MAX_TOOLS; ++i) {
        if (!bus->slots[i].registered) {
            continue;
        }
        if (out_specs && written < max_specs) {
            out_specs[written] = bus->slots[i].spec;
        }
        written++;
    }
    return written;
}

uint32_t kn_tool_bus_list_by_kind(const kn_tool_bus_t *bus,
                                  int32_t kind,
                                  kn_tool_spec_t *out_specs,
                                  uint32_t max_specs) {
    uint32_t i;
    uint32_t written = 0u;
    if (!bus) {
        return 0u;
    }
    for (i = 0u; i < KN_TOOL_BUS_MAX_TOOLS; ++i) {
        if (!bus->slots[i].registered || bus->slots[i].spec.kind != kind) {
            continue;
        }
        if (out_specs && written < max_specs) {
            out_specs[written] = bus->slots[i].spec;
        }
        written++;
    }
    return written;
}

int32_t kn_tool_bus_can_exec(const kn_tool_bus_t *bus,
                             uint32_t tool_id,
                             const kn_tool_bus_ctx_t *ctx,
                             float *out_cooldown_remaining_s) {
    const kn_tool_slot_t *slot;
    uint64_t bit;
    if (out_cooldown_remaining_s) {
        *out_cooldown_remaining_s = 0.0f;
    }
    if (!bus || !ctx) {
        return KN_ADAPTER_ERR_NULL;
    }
    if (tool_id >= KN_TOOL_BUS_MAX_TOOLS) {
        return KN_ADAPTER_ERR_INVALID_ARG;
    }
    slot = &bus->slots[tool_id];
    if (!slot->registered || !slot->enabled) {
        return KN_ADAPTER_ERR_UNAVAILABLE;
    }
    bit = ((uint64_t)1u) << tool_id;
    if ((ctx->allow_mask & bit) == 0u) {
        return KN_ADAPTER_ERR_UNAVAILABLE;
    }
    if (slot->spec.requires_alive && !ctx->alive) {
        return KN_ADAPTER_ERR_UNAVAILABLE;
    }
    if (slot->spec.requires_buy_zone && !ctx->in_buy_zone) {
        return KN_ADAPTER_ERR_UNAVAILABLE;
    }
    if (slot->spec.cost > 0) {
        if (!ctx->economy_enabled) {
            return KN_ADAPTER_ERR_UNSUPPORTED;
        }
        if (ctx->money < slot->spec.cost) {
            return KN_ADAPTER_ERR_INSUFFICIENT_FUNDS;
        }
    }
    if (slot->spec.cooldown_s > 0.0f && slot->last_used_s >= 0.0) {
        double elapsed = ctx->now_s - slot->last_used_s;
        if (elapsed >= 0.0 && elapsed < (double)slot->spec.cooldown_s) {
            if (out_cooldown_remaining_s) {
                double rem = (double)slot->spec.cooldown_s - elapsed;
                *out_cooldown_remaining_s = (rem > 0.0) ? (float)rem : 0.0f;
            }
            return KN_ADAPTER_ERR_COOLDOWN;
        }
    }
    return KN_ADAPTER_OK;
}

uint64_t kn_tool_bus_availability_mask(const kn_tool_bus_t *bus,
                                       const kn_tool_bus_ctx_t *ctx) {
    uint64_t mask = 0u;
    uint64_t pending;
    if (!bus || !ctx) {
        return 0u;
    }
    pending = bus->registered_mask & bus->enabled_mask & ctx->allow_mask;
    while (pending != 0u) {
        uint32_t i = (uint32_t)__builtin_ctzll(pending);
        pending &= (pending - 1u);
        if (kn_tool_bus_can_exec(bus, i, ctx, NULL) == KN_ADAPTER_OK) {
            mask |= (((uint64_t)1u) << i);
        }
    }
    return mask;
}

int32_t kn_tool_bus_dispatch(kn_tool_bus_t *bus,
                             const kn_tool_bus_ctx_t *ctx,
                             const kn_tool_call_t *call,
                             kn_tool_result_t *out_result) {
    kn_tool_slot_t *slot;
    int32_t gate_rc;
    int32_t handler_rc;
    float cd_rem = 0.0f;
    kn_tool_result_t local_res;

    if (!bus || !ctx || !call) {
        set_result(out_result, KN_ADAPTER_ERR_NULL, 0, 0.0f, "null argument");
        return KN_ADAPTER_ERR_NULL;
    }
    gate_rc = kn_tool_bus_can_exec(bus, call->tool_id, ctx, &cd_rem);
    if (gate_rc != KN_ADAPTER_OK) {
        set_result(out_result, gate_rc, 0, cd_rem, kn_adapter_status_str(gate_rc));
        return gate_rc;
    }

    slot = &bus->slots[call->tool_id];
    if (call->kind != slot->spec.kind) {
        set_result(out_result, KN_ADAPTER_ERR_INVALID_ARG, 0, 0.0f, "tool kind mismatch");
        return KN_ADAPTER_ERR_INVALID_ARG;
    }

    if (slot->spec.param_type == KN_PARAM_FLOAT) {
        if (!isfinite(call->arg_f32)) {
            set_result(out_result, KN_ADAPTER_ERR_INVALID_ARG, 0, 0.0f, "non-finite float arg");
            return KN_ADAPTER_ERR_INVALID_ARG;
        }
        if (slot->spec.param_max > slot->spec.param_min &&
            (call->arg_f32 < slot->spec.param_min || call->arg_f32 > slot->spec.param_max)) {
            set_result(out_result, KN_ADAPTER_ERR_INVALID_ARG, 0, 0.0f, "float arg out of range");
            return KN_ADAPTER_ERR_INVALID_ARG;
        }
    } else if (slot->spec.param_type == KN_PARAM_INT) {
        if (slot->spec.param_max > slot->spec.param_min &&
            ((float)call->arg_i32 < slot->spec.param_min ||
             (float)call->arg_i32 > slot->spec.param_max)) {
            set_result(out_result, KN_ADAPTER_ERR_INVALID_ARG, 0, 0.0f, "int arg out of range");
            return KN_ADAPTER_ERR_INVALID_ARG;
        }
    }

    memset(&local_res, 0, sizeof(local_res));
    handler_rc = slot->handler(slot->user_ctx, &slot->spec, call, &local_res);
    if (handler_rc == KN_ADAPTER_OK) {
        slot->last_used_s = ctx->now_s;
        slot->exec_count++;
        local_res.status = KN_ADAPTER_OK;
        if (local_res.cost_charged == 0 && slot->spec.cost > 0) {
            local_res.cost_charged = slot->spec.cost;
        }
        if (local_res.cooldown_applied_s <= 0.0f && slot->spec.cooldown_s > 0.0f) {
            local_res.cooldown_applied_s = slot->spec.cooldown_s;
        }
    } else if (local_res.status == KN_ADAPTER_OK) {
        local_res.status = handler_rc;
    }

    if (out_result) {
        *out_result = local_res;
    }
    return handler_rc;
}

static int append_str(char *buf, size_t cap, size_t *pos, const char *s) {
    size_t len = strlen(s);
    if (*pos + len >= cap) {
        return -1;
    }
    memcpy(buf + *pos, s, len);
    *pos += len;
    buf[*pos] = '\0';
    return 0;
}

static int append_json_escaped(char *buf, size_t cap, size_t *pos, const char *s) {
    static const char hex[] = "0123456789abcdef";
    const unsigned char *p = (const unsigned char *)(s ? s : "");
    while (*p != '\0') {
        unsigned char c = *p++;
        const char *esc = NULL;
        if (c == '"') esc = "\\\"";
        else if (c == '\\') esc = "\\\\";
        else if (c == '\b') esc = "\\b";
        else if (c == '\f') esc = "\\f";
        else if (c == '\n') esc = "\\n";
        else if (c == '\r') esc = "\\r";
        else if (c == '\t') esc = "\\t";
        if (esc) {
            if (append_str(buf, cap, pos, esc) != 0) {
                return -1;
            }
        } else if (c < 0x20u) {
            char u[7];
            u[0] = '\\';
            u[1] = 'u';
            u[2] = '0';
            u[3] = '0';
            u[4] = hex[(c >> 4) & 0x0fu];
            u[5] = hex[c & 0x0fu];
            u[6] = '\0';
            if (append_str(buf, cap, pos, u) != 0) {
                return -1;
            }
        } else {
            if (*pos + 1u >= cap) {
                return -1;
            }
            buf[*pos] = (char)c;
            *pos += 1u;
            buf[*pos] = '\0';
        }
    }
    return 0;
}

int32_t kn_tool_bus_describe_json(const kn_tool_bus_t *bus,
                                  char *out_buf,
                                  size_t out_cap,
                                  size_t *out_len) {
    size_t pos = 0u;
    uint32_t i;
    int first = 1;
    char entry[256];

    if (!bus || !out_buf || out_cap < 3u) {
        return KN_ADAPTER_ERR_NULL;
    }
    out_buf[0] = '\0';
    if (append_str(out_buf, out_cap, &pos, "[") != 0) {
        return KN_ADAPTER_ERR_CAPACITY;
    }

    for (i = 0u; i < KN_TOOL_BUS_MAX_TOOLS; ++i) {
        const kn_tool_spec_t *sp;
        int n;
        if (!bus->slots[i].registered) {
            continue;
        }
        sp = &bus->slots[i].spec;
        if (!first) {
            if (append_str(out_buf, out_cap, &pos, ",") != 0) {
                return KN_ADAPTER_ERR_CAPACITY;
            }
        }
        first = 0;
        n = snprintf(entry, sizeof(entry),
                     "{\"id\":%u,\"kind\":\"%s\",\"name\":\"",
                     sp->tool_id, kn_tool_kind_str(sp->kind));
        if (n < 0 || (size_t)n >= sizeof(entry)) {
            return KN_ADAPTER_ERR_INTERNAL;
        }
        if (append_str(out_buf, out_cap, &pos, entry) != 0 ||
            append_json_escaped(out_buf, out_cap, &pos, sp->name) != 0) {
            return KN_ADAPTER_ERR_CAPACITY;
        }
        n = snprintf(entry, sizeof(entry),
                     "\",\"cost\":%d,\"cooldown_s\":%.2f,\"buy_zone\":%d,"
                     "\"requires_alive\":%d,\"enabled\":%d}",
                     sp->cost, (double)sp->cooldown_s, sp->requires_buy_zone,
                     sp->requires_alive, bus->slots[i].enabled);
        if (n < 0 || (size_t)n >= sizeof(entry)) {
            return KN_ADAPTER_ERR_INTERNAL;
        }
        if (append_str(out_buf, out_cap, &pos, entry) != 0) {
            return KN_ADAPTER_ERR_CAPACITY;
        }
    }

    if (append_str(out_buf, out_cap, &pos, "]") != 0) {
        return KN_ADAPTER_ERR_CAPACITY;
    }
    if (out_len) {
        *out_len = pos;
    }
    return KN_ADAPTER_OK;
}
