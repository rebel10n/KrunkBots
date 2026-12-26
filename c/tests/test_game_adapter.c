#include <assert.h>
#include <math.h>
#include <stdio.h>
#include <string.h>

#include "kn_game_adapter.h"
#include "kn_tool_bus.h"

/* ------------------------------------------------------------------------- */
/* Mock Game Adapter backed by kn_rule_set_t + kn_tool_bus_t                 */
/* ------------------------------------------------------------------------- */

typedef struct mock_game_state {
    kn_rule_set_t rules;
    kn_tool_bus_t bus;
    double now_s;
    uint64_t tick;
    int32_t alive;
    int32_t in_buy_zone;
    int32_t money;
    int32_t equipped_slot;
    int32_t smokes_thrown;
    int32_t radio_calls;
    int32_t menu_actions;
    float cvar_sensitivity;
    kn_motor_cmd_t last_motor;
    int32_t motor_count;
} mock_game_state_t;

static int32_t handle_equip_weapon(void *user_ctx, const kn_tool_spec_t *spec,
                                   const kn_tool_call_t *call,
                                   kn_tool_result_t *out_res) {
    mock_game_state_t *st = (mock_game_state_t *)user_ctx;
    (void)spec;
    st->equipped_slot = call->arg_i32;
    snprintf(out_res->message, sizeof(out_res->message), "equipped slot %d", call->arg_i32);
    return KN_ADAPTER_OK;
}

static int32_t handle_buy_item(void *user_ctx, const kn_tool_spec_t *spec,
                               const kn_tool_call_t *call,
                               kn_tool_result_t *out_res) {
    mock_game_state_t *st = (mock_game_state_t *)user_ctx;
    (void)call;
    if (st->money < spec->cost) {
        return KN_ADAPTER_ERR_INSUFFICIENT_FUNDS;
    }
    st->money -= spec->cost;
    out_res->cost_charged = spec->cost;
    snprintf(out_res->message, sizeof(out_res->message), "bought %s", spec->name);
    return KN_ADAPTER_OK;
}

static int32_t handle_use_utility(void *user_ctx, const kn_tool_spec_t *spec,
                                  const kn_tool_call_t *call,
                                  kn_tool_result_t *out_res) {
    mock_game_state_t *st = (mock_game_state_t *)user_ctx;
    (void)spec;
    (void)call;
    st->smokes_thrown++;
    snprintf(out_res->message, sizeof(out_res->message), "threw utility #%d", st->smokes_thrown);
    return KN_ADAPTER_OK;
}

static int32_t handle_menu_action(void *user_ctx, const kn_tool_spec_t *spec,
                                  const kn_tool_call_t *call,
                                  kn_tool_result_t *out_res) {
    mock_game_state_t *st = (mock_game_state_t *)user_ctx;
    (void)spec;
    (void)call;
    st->menu_actions++;
    snprintf(out_res->message, sizeof(out_res->message), "menu action %s", call->key);
    return KN_ADAPTER_OK;
}

static int32_t handle_set_setting(void *user_ctx, const kn_tool_spec_t *spec,
                                  const kn_tool_call_t *call,
                                  kn_tool_result_t *out_res) {
    mock_game_state_t *st = (mock_game_state_t *)user_ctx;
    (void)spec;
    st->cvar_sensitivity = call->arg_f32;
    snprintf(out_res->message, sizeof(out_res->message), "set %s=%.2f",
             call->key[0] ? call->key : "sensitivity", (double)call->arg_f32);
    return KN_ADAPTER_OK;
}

static int32_t handle_radio_call(void *user_ctx, const kn_tool_spec_t *spec,
                                 const kn_tool_call_t *call,
                                 kn_tool_result_t *out_res) {
    mock_game_state_t *st = (mock_game_state_t *)user_ctx;
    (void)spec;
    (void)call;
    st->radio_calls++;
    snprintf(out_res->message, sizeof(out_res->message), "radio %d", call->arg_i32);
    return KN_ADAPTER_OK;
}

static void make_bus_ctx(const mock_game_state_t *st, kn_tool_bus_ctx_t *out) {
    memset(out, 0, sizeof(*out));
    out->now_s = st->now_s;
    out->alive = st->alive;
    out->in_buy_zone = (st->in_buy_zone && st->rules.buy_zone_active) ? 1 : 0;
    out->economy_enabled = st->rules.economy_enabled;
    out->money = st->money;
    out->allow_mask = KN_TOOL_MASK_ALL;
}

static int32_t mock_poll_frame(void *ctx, kn_world_frame_t *out_frame) {
    mock_game_state_t *st = (mock_game_state_t *)ctx;
    kn_tool_bus_ctx_t bctx;
    memset(out_frame, 0, sizeof(*out_frame));

    out_frame->tick = ++st->tick;
    out_frame->timestamp_s = st->now_s;
    out_frame->dt_s = 1.0f / st->rules.tick_rate_hz;
    out_frame->match_id = 42u;
    out_frame->map_id = 1;
    snprintf(out_frame->map_name, sizeof(out_frame->map_name), "%s_map", st->rules.mode_name);
    out_frame->self_index = 0;
    out_frame->player_count = 2u;

    /* Self player */
    out_frame->players[0].player_uid = 1001u;
    out_frame->players[0].entity_id = 1;
    out_frame->players[0].team = 1;
    out_frame->players[0].alive = st->alive;
    out_frame->players[0].on_ground = 1;
    out_frame->players[0].hp = 100.0f;
    out_frame->players[0].max_hp = 100.0f;
    out_frame->players[0].weapon_slot = st->equipped_slot;
    out_frame->players[0].money = st->money;
    snprintf(out_frame->players[0].name, sizeof(out_frame->players[0].name), "bot_self");

    /* Enemy player */
    out_frame->players[1].player_uid = 2002u;
    out_frame->players[1].entity_id = 2;
    out_frame->players[1].team = 2;
    out_frame->players[1].alive = 1;
    out_frame->players[1].visible = 1;
    out_frame->players[1].pos.x = 120.0f;
    out_frame->players[1].pos.y = 0.0f;
    out_frame->players[1].pos.z = 0.0f;
    out_frame->players[1].hp = 85.0f;
    out_frame->players[1].max_hp = 100.0f;
    snprintf(out_frame->players[1].name, sizeof(out_frame->players[1].name), "foe_1");

    out_frame->round_number = 3;
    out_frame->round_phase = st->rules.round_phase;
    out_frame->round_time_left_s = st->rules.time_left_s;
    out_frame->bomb_state = st->rules.bomb_state;
    out_frame->self_in_buy_zone = st->in_buy_zone;
    out_frame->self_money = st->money;
    out_frame->rules = st->rules;

    make_bus_ctx(st, &bctx);
    out_frame->available_tools_mask = kn_tool_bus_availability_mask(&st->bus, &bctx);
    return KN_ADAPTER_OK;
}

static int32_t mock_submit_motor(void *ctx, const kn_motor_cmd_t *cmd) {
    mock_game_state_t *st = (mock_game_state_t *)ctx;
    st->last_motor = *cmd;
    st->motor_count++;
    return KN_ADAPTER_OK;
}

static int32_t mock_exec_tool(void *ctx, const kn_tool_call_t *call,
                              kn_tool_result_t *out_result) {
    mock_game_state_t *st = (mock_game_state_t *)ctx;
    kn_tool_bus_ctx_t bctx;
    make_bus_ctx(st, &bctx);
    return kn_tool_bus_dispatch(&st->bus, &bctx, call, out_result);
}

static int32_t mock_raycast(void *ctx, kn_vec3_t origin, kn_vec3_t end,
                            uint32_t mask, kn_raycast_hit_t *out_hit) {
    (void)ctx;
    (void)mask;
    memset(out_hit, 0, sizeof(*out_hit));
    if (origin.x < 50.0f && end.x > 50.0f && origin.y < 10.0f) {
        out_hit->hit = 1;
        out_hit->fraction = (50.0f - origin.x) / (end.x - origin.x);
        out_hit->distance = 50.0f - origin.x;
        out_hit->hit_pos.x = 50.0f;
        out_hit->hit_pos.y = origin.y;
        out_hit->hit_pos.z = origin.z;
        out_hit->hit_normal.x = -1.0f;
        out_hit->hit_entity_id = -1;
    } else {
        float dx = end.x - origin.x;
        float dy = end.y - origin.y;
        float dz = end.z - origin.z;
        out_hit->hit = 0;
        out_hit->fraction = 1.0f;
        out_hit->distance = sqrtf(dx * dx + dy * dy + dz * dz);
        out_hit->hit_pos = end;
        out_hit->hit_entity_id = -1;
    }
    return KN_ADAPTER_OK;
}

static int32_t mock_get_rules(void *ctx, kn_rule_set_t *out_rules) {
    mock_game_state_t *st = (mock_game_state_t *)ctx;
    *out_rules = st->rules;
    return KN_ADAPTER_OK;
}

static int32_t mock_list_tools(void *ctx, kn_tool_spec_t *out_specs,
                               uint32_t max_specs, uint32_t *out_count) {
    mock_game_state_t *st = (mock_game_state_t *)ctx;
    *out_count = kn_tool_bus_list(&st->bus, out_specs, max_specs);
    return KN_ADAPTER_OK;
}

static const kn_game_adapter_vtable_t g_mock_vtable = {
    KN_GAME_ADAPTER_ABI_VERSION,
    "mock_unified_adapter",
    mock_poll_frame,
    mock_submit_motor,
    mock_exec_tool,
    mock_raycast,
    mock_get_rules,
    mock_list_tools
};

static void register_tool(kn_tool_bus_t *bus, uint32_t id, kn_tool_kind_t kind,
                          const char *name, kn_tool_param_type_t ptype,
                          int32_t cost, float cd_s, int32_t buy_zone,
                          int32_t req_alive, float pmin, float pmax,
                          kn_tool_handler_fn fn, void *ctx) {
    kn_tool_spec_t sp;
    memset(&sp, 0, sizeof(sp));
    sp.tool_id = id;
    sp.kind = kind;
    snprintf(sp.name, sizeof(sp.name), "%s", name);
    snprintf(sp.description, sizeof(sp.description), "tool %s", name);
    sp.param_type = ptype;
    sp.cost = cost;
    sp.cooldown_s = cd_s;
    sp.requires_buy_zone = buy_zone;
    sp.requires_alive = req_alive;
    sp.param_min = pmin;
    sp.param_max = pmax;
    assert(kn_tool_bus_register(bus, &sp, fn, ctx) == KN_ADAPTER_OK);
}

/* ------------------------------------------------------------------------- */
/* Engine-agnostic brain tick using only kn_game_adapter_t                   */
/* ------------------------------------------------------------------------- */

static void run_unified_brain_tick(const kn_game_adapter_t *adapter) {
    kn_rule_set_t rules;
    kn_world_frame_t frame;
    kn_raycast_hit_t hit;
    kn_motor_cmd_t motor;
    kn_tool_spec_t specs[16];
    uint32_t tool_count = 0u;
    kn_vec3_t a = {0.0f, 0.0f, 0.0f};
    kn_vec3_t b = {100.0f, 0.0f, 0.0f};

    assert(kn_game_adapter_get_rules(adapter, &rules) == KN_ADAPTER_OK);
    assert(kn_rule_set_validate(&rules) == KN_ADAPTER_OK);
    assert(kn_game_adapter_poll_frame(adapter, &frame) == KN_ADAPTER_OK);
    assert(kn_game_adapter_list_tools(adapter, specs, 16u, &tool_count) == KN_ADAPTER_OK);
    assert(tool_count > 0u);
    assert(kn_game_adapter_raycast(adapter, a, b, KN_RAY_MASK_WORLD, &hit) == KN_ADAPTER_OK);
    assert(hit.hit == 1 && fabsf(hit.distance - 50.0f) < 1e-4f);

    memset(&motor, 0, sizeof(motor));
    motor.move_forward = 1.0f;
    if (rules.movement_model == KN_MOVE_BHOP_SLIDE) {
        motor.buttons = KN_BTN_JUMP | KN_BTN_CROUCH;
    } else {
        motor.buttons = KN_BTN_WALK;
    }
    assert(kn_game_adapter_submit_motor(adapter, &motor) == KN_ADAPTER_OK);
}

/* ------------------------------------------------------------------------- */
/* Test cases                                                                */
/* ------------------------------------------------------------------------- */

static void test_rule_presets_and_validation(void) {
    kn_rule_set_t kr_ffa, kr_hp, cs_bomb, cs_hostage, bad;

    kn_rule_set_preset_krunker_ffa(&kr_ffa);
    assert(kn_rule_set_validate(&kr_ffa) == KN_ADAPTER_OK);
    assert(kr_ffa.game_id == KN_GAME_KRUNKER);
    assert(kr_ffa.objective_type == KN_OBJ_FFA);
    assert(kr_ffa.respawn_allowed == 1);
    assert(kr_ffa.friendly_fire == 0);
    assert(kr_ffa.economy_enabled == 0);
    assert(kr_ffa.round_based == 0);
    assert(kr_ffa.movement_model == KN_MOVE_BHOP_SLIDE);
    assert(kr_ffa.recoil_model == KN_RECOIL_SIMPLE_KICK);
    assert(kr_ffa.max_players == 8u);
    assert(strcmp(kn_objective_type_str(kr_ffa.objective_type), "FFA") == 0);

    kn_rule_set_preset_krunker_hardpoint(&kr_hp);
    assert(kn_rule_set_validate(&kr_hp) == KN_ADAPTER_OK);
    assert(kr_hp.objective_type == KN_OBJ_HARDPOINT);

    kn_rule_set_preset_cs_bomb(&cs_bomb);
    assert(kn_rule_set_validate(&cs_bomb) == KN_ADAPTER_OK);
    assert(cs_bomb.game_id == KN_GAME_CS15_SOURCE);
    assert(cs_bomb.objective_type == KN_OBJ_BOMB);
    assert(cs_bomb.respawn_allowed == 0);
    assert(cs_bomb.friendly_fire == 1);
    assert(cs_bomb.economy_enabled == 1);
    assert(cs_bomb.round_based == 1);
    assert(cs_bomb.rounds_to_win == 13);
    assert(cs_bomb.buy_zone_active == 1);
    assert(cs_bomb.bomb_state == KN_BOMB_CARRIED);
    assert(cs_bomb.movement_model == KN_MOVE_COUNTER_STRAFE);
    assert(cs_bomb.recoil_model == KN_RECOIL_SPRAY_PATTERN);
    assert(cs_bomb.max_players == 10u);
    assert(strcmp(kn_objective_type_str(cs_bomb.objective_type), "BOMB") == 0);

    kn_rule_set_preset_cs_hostage(&cs_hostage);
    assert(kn_rule_set_validate(&cs_hostage) == KN_ADAPTER_OK);
    assert(cs_hostage.objective_type == KN_OBJ_HOSTAGE);
    assert(cs_hostage.bomb_state == KN_BOMB_NONE);

    bad = cs_bomb;
    bad.abi_version = 999u;
    assert(kn_rule_set_validate(&bad) == KN_ADAPTER_ERR_INVALID_ARG);

    bad = cs_bomb;
    bad.max_players = 0u;
    assert(kn_rule_set_validate(&bad) == KN_ADAPTER_ERR_INVALID_ARG);

    bad = cs_bomb;
    bad.time_left_s = -1.0f;
    assert(kn_rule_set_validate(&bad) == KN_ADAPTER_ERR_INVALID_ARG);

    assert(kn_rule_set_validate(NULL) == KN_ADAPTER_ERR_NULL);
}

static void test_krunker_and_cs_adapters_and_tool_bus(void) {
    mock_game_state_t kr_st;
    mock_game_state_t cs_st;
    kn_game_adapter_t kr_adapter;
    kn_game_adapter_t cs_adapter;
    kn_world_frame_t frame;
    kn_tool_call_t call;
    kn_tool_result_t res;
    kn_tool_bus_ctx_t bctx;
    float cd_rem = 0.0f;
    char json_buf[2048];
    size_t json_len = 0u;
    kn_tool_spec_t by_kind[8];

    /* --- 1. Krunker FFA adapter setup --- */
    memset(&kr_st, 0, sizeof(kr_st));
    kn_rule_set_preset_krunker_ffa(&kr_st.rules);
    kn_tool_bus_init(&kr_st.bus);
    kr_st.now_s = 10.0;
    kr_st.alive = 1;
    kr_st.cvar_sensitivity = 1.0f;

    register_tool(&kr_st.bus, 0u, TOOL_EQUIP_WEAPON, "equip_slot", KN_PARAM_INT,
                  0, 0.25f, 0, 1, 0.0f, 2.0f, handle_equip_weapon, &kr_st);
    register_tool(&kr_st.bus, 1u, TOOL_MENU_ACTION, "respawn_click", KN_PARAM_NONE,
                  0, 0.50f, 0, 0, 0.0f, 0.0f, handle_menu_action, &kr_st);
    register_tool(&kr_st.bus, 2u, TOOL_SET_SETTING, "set_sens", KN_PARAM_FLOAT,
                  0, 0.0f, 0, 0, 0.1f, 10.0f, handle_set_setting, &kr_st);
    register_tool(&kr_st.bus, 3u, TOOL_BUY_ITEM, "paid_test", KN_PARAM_NONE,
                  500, 0.0f, 0, 1, 0.0f, 0.0f, handle_buy_item, &kr_st);

    kr_adapter.vtable = &g_mock_vtable;
    kr_adapter.ctx = &kr_st;
    assert(kn_game_adapter_validate(&kr_adapter) == KN_ADAPTER_OK);

    run_unified_brain_tick(&kr_adapter);
    assert(kr_st.motor_count == 1);
    assert((kr_st.last_motor.buttons & (KN_BTN_JUMP | KN_BTN_CROUCH)) ==
           (KN_BTN_JUMP | KN_BTN_CROUCH));

    /* Paid tool must be rejected when economy_enabled == 0 */
    memset(&call, 0, sizeof(call));
    call.tool_id = 3u;
    call.kind = TOOL_BUY_ITEM;
    assert(kn_game_adapter_exec_tool(&kr_adapter, &call, &res) == KN_ADAPTER_ERR_UNSUPPORTED);

    /* Setting cvar within range succeeds; out of range fails */
    memset(&call, 0, sizeof(call));
    call.tool_id = 2u;
    call.kind = TOOL_SET_SETTING;
    call.arg_f32 = 2.5f;
    snprintf(call.key, sizeof(call.key), "sensitivity");
    assert(kn_game_adapter_exec_tool(&kr_adapter, &call, &res) == KN_ADAPTER_OK);
    assert(fabsf(kr_st.cvar_sensitivity - 2.5f) < 1e-5f);

    call.arg_f32 = 99.0f;
    assert(kn_game_adapter_exec_tool(&kr_adapter, &call, &res) == KN_ADAPTER_ERR_INVALID_ARG);

    /* --- 2. CS Bomb Defusal adapter setup --- */
    memset(&cs_st, 0, sizeof(cs_st));
    kn_rule_set_preset_cs_bomb(&cs_st.rules);
    kn_tool_bus_init(&cs_st.bus);
    cs_st.now_s = 100.0;
    cs_st.alive = 1;
    cs_st.in_buy_zone = 1;
    cs_st.money = 3100;
    cs_st.cvar_sensitivity = 1.5f;

    register_tool(&cs_st.bus, 0u, TOOL_EQUIP_WEAPON, "equip_slot", KN_PARAM_INT,
                  0, 0.20f, 0, 1, 1.0f, 5.0f, handle_equip_weapon, &cs_st);
    register_tool(&cs_st.bus, 1u, TOOL_BUY_ITEM, "buy_ak47", KN_PARAM_NONE,
                  2700, 0.0f, 1, 1, 0.0f, 0.0f, handle_buy_item, &cs_st);
    register_tool(&cs_st.bus, 2u, TOOL_BUY_ITEM, "buy_smoke", KN_PARAM_NONE,
                  300, 0.0f, 1, 1, 0.0f, 0.0f, handle_buy_item, &cs_st);
    register_tool(&cs_st.bus, 3u, TOOL_USE_UTILITY, "throw_smoke", KN_PARAM_VEC3,
                  0, 1.50f, 0, 1, 0.0f, 0.0f, handle_use_utility, &cs_st);
    register_tool(&cs_st.bus, 4u, TOOL_MENU_ACTION, "open_buy_menu", KN_PARAM_NONE,
                  0, 0.0f, 0, 0, 0.0f, 0.0f, handle_menu_action, &cs_st);
    register_tool(&cs_st.bus, 5u, TOOL_SET_SETTING, "set_cvar", KN_PARAM_FLOAT,
                  0, 0.0f, 0, 0, 0.1f, 8.0f, handle_set_setting, &cs_st);
    register_tool(&cs_st.bus, 6u, TOOL_RADIO_CALL, "radio_backup", KN_PARAM_INT,
                  0, 3.00f, 0, 1, 0.0f, 10.0f, handle_radio_call, &cs_st);

    cs_adapter.vtable = &g_mock_vtable;
    cs_adapter.ctx = &cs_st;
    assert(kn_game_adapter_validate(&cs_adapter) == KN_ADAPTER_OK);

    run_unified_brain_tick(&cs_adapter);
    assert(cs_st.motor_count == 1);
    assert(cs_st.last_motor.buttons == KN_BTN_WALK);

    /* All 7 tools available initially in buy zone with $3100 */
    assert(kn_game_adapter_poll_frame(&cs_adapter, &frame) == KN_ADAPTER_OK);
    assert(frame.available_tools_mask == 0x7Fu);

    /* Buy AK-47 ($2700): succeeds, money drops to $400 */
    memset(&call, 0, sizeof(call));
    call.tool_id = 1u;
    call.kind = TOOL_BUY_ITEM;
    assert(kn_game_adapter_exec_tool(&cs_adapter, &call, &res) == KN_ADAPTER_OK);
    assert(res.cost_charged == 2700);
    assert(cs_st.money == 400);

    /* Second AK-47 fails with INSUFFICIENT_FUNDS; buy_ak47 bit cleared, buy_smoke still set */
    assert(kn_game_adapter_exec_tool(&cs_adapter, &call, &res) ==
           KN_ADAPTER_ERR_INSUFFICIENT_FUNDS);
    assert(kn_game_adapter_poll_frame(&cs_adapter, &frame) == KN_ADAPTER_OK);
    assert((frame.available_tools_mask & (1ull << 1u)) == 0u);
    assert((frame.available_tools_mask & (1ull << 2u)) != 0u);

    /* Leave buy zone: buy_smoke bit clears and returns UNAVAILABLE */
    cs_st.in_buy_zone = 0;
    memset(&call, 0, sizeof(call));
    call.tool_id = 2u;
    call.kind = TOOL_BUY_ITEM;
    assert(kn_game_adapter_exec_tool(&cs_adapter, &call, &res) == KN_ADAPTER_ERR_UNAVAILABLE);

    /* Throw smoke: succeeds, then hits cooldown for 1.5s */
    memset(&call, 0, sizeof(call));
    call.tool_id = 3u;
    call.kind = TOOL_USE_UTILITY;
    call.arg_vec3.x = 10.0f;
    assert(kn_game_adapter_exec_tool(&cs_adapter, &call, &res) == KN_ADAPTER_OK);
    assert(cs_st.smokes_thrown == 1);

    cs_st.now_s = 100.5;
    make_bus_ctx(&cs_st, &bctx);
    assert(kn_tool_bus_can_exec(&cs_st.bus, 3u, &bctx, &cd_rem) == KN_ADAPTER_ERR_COOLDOWN);
    assert(fabsf(cd_rem - 1.0f) < 1e-4f);
    assert(kn_game_adapter_exec_tool(&cs_adapter, &call, &res) == KN_ADAPTER_ERR_COOLDOWN);

    /* Advance past cooldown: succeeds again */
    cs_st.now_s = 101.6;
    assert(kn_game_adapter_exec_tool(&cs_adapter, &call, &res) == KN_ADAPTER_OK);
    assert(cs_st.smokes_thrown == 2);

    /* Radio call + kind mismatch check */
    memset(&call, 0, sizeof(call));
    call.tool_id = 6u;
    call.kind = TOOL_MENU_ACTION; /* wrong kind */
    assert(kn_game_adapter_exec_tool(&cs_adapter, &call, &res) == KN_ADAPTER_ERR_INVALID_ARG);
    call.kind = TOOL_RADIO_CALL;
    call.arg_i32 = 2;
    assert(kn_game_adapter_exec_tool(&cs_adapter, &call, &res) == KN_ADAPTER_OK);
    assert(cs_st.radio_calls == 1);

    /* When dead: requires_alive tools unavailable, menu/setting remain available */
    cs_st.alive = 0;
    assert(kn_game_adapter_poll_frame(&cs_adapter, &frame) == KN_ADAPTER_OK);
    assert(frame.available_tools_mask == ((1ull << 4u) | (1ull << 5u)));

    /* Dynamic disable */
    assert(kn_tool_bus_set_enabled(&cs_st.bus, 4u, 0) == KN_ADAPTER_OK);
    assert(kn_game_adapter_poll_frame(&cs_adapter, &frame) == KN_ADAPTER_OK);
    assert(frame.available_tools_mask == (1ull << 5u));

    /* Intentional zero allow_mask must stay 0 (all tools disabled) */
    frame.available_tools_mask = 0u;
    kn_tool_bus_ctx_from_frame(&frame, &bctx);
    assert(bctx.allow_mask == 0u);
    assert(kn_tool_bus_availability_mask(&cs_st.bus, &bctx) == 0u);

    /* Schema introspection */
    assert(kn_tool_bus_find_by_name(&cs_st.bus, "buy_ak47") != NULL);
    assert(kn_tool_bus_find_by_id(&cs_st.bus, 1u)->cost == 2700);
    assert(kn_tool_bus_list_by_kind(&cs_st.bus, TOOL_BUY_ITEM, by_kind, 8u) == 2u);
    assert(kn_tool_bus_describe_json(&cs_st.bus, json_buf, sizeof(json_buf), &json_len) ==
           KN_ADAPTER_OK);
    assert(json_len > 20u);
    assert(strstr(json_buf, "\"name\":\"buy_ak47\"") != NULL);
    assert(strstr(json_buf, "\"kind\":\"TOOL_RADIO_CALL\"") != NULL);
}

int main(void) {
    test_rule_presets_and_validation();
    test_krunker_and_cs_adapters_and_tool_bus();
    printf("test_game_adapter: ALL PASS\n");
    return 0;
}
