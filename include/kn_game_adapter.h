#ifndef KN_GAME_ADAPTER_H
#define KN_GAME_ADAPTER_H

/*
 * Unified Multi-Game C11 Adapter ABI, Parameterized Gamemode/Rule Descriptor,
 * and First-Class Tool Contract for KrunkBots.
 *
 * Designed to compile cleanly as both pure C11 and C++17 with strict warnings:
 *   cc  -std=c11   -O3 -Wall -Wextra -Werror -fsyntax-only include/kn_game_adapter.h
 *   c++ -std=c++17 -O2 -Wall -Wextra -Werror -fsyntax-only include/kn_game_adapter.h
 *
 * Coordinate and angle conventions across the ABI boundary:
 *   - View angles (yaw_rad, pitch_rad) are in RADIANS.
 *   - Positions/velocities are in the adapter's world units (consistent with
 *     raycast origin/end and hit_pos).
 *   - Booleans use int32_t (0 = false, non-zero = true) for C11/C++/Rust FFI safety.
 */

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#if defined(__cplusplus)
#define KN_ADAPTER_STATIC_ASSERT(cond, msg) static_assert((cond), msg)
#else
#define KN_ADAPTER_STATIC_ASSERT(cond, msg) _Static_assert((cond), msg)
#endif

#define KN_GAME_ADAPTER_ABI_VERSION 1u

#define KN_MAX_PLAYERS 64u
#define KN_MAX_OBJECTIVES 8u
#define KN_MAX_TOOLS 64u
#define KN_ENTITY_NAME_LEN 32u
#define KN_MAP_NAME_LEN 64u
#define KN_MODE_NAME_LEN 32u
#define KN_TOOL_NAME_LEN 32u
#define KN_TOOL_DESC_LEN 64u
#define KN_TOOL_KEY_LEN 32u
#define KN_TOOL_STR_LEN 64u

/* Status / error codes returned by adapter and tool bus functions. */
typedef enum kn_adapter_status {
    KN_ADAPTER_OK = 0,
    KN_ADAPTER_ERR_NULL = -1,
    KN_ADAPTER_ERR_INVALID_ARG = -2,
    KN_ADAPTER_ERR_UNSUPPORTED = -3,
    KN_ADAPTER_ERR_NOT_READY = -4,
    KN_ADAPTER_ERR_COOLDOWN = -5,
    KN_ADAPTER_ERR_INSUFFICIENT_FUNDS = -6,
    KN_ADAPTER_ERR_UNAVAILABLE = -7,
    KN_ADAPTER_ERR_CAPACITY = -8,
    KN_ADAPTER_ERR_INTERNAL = -9
} kn_adapter_status_t;

/* Target game / engine family identifier. */
typedef enum kn_game_id {
    KN_GAME_UNKNOWN = 0,
    KN_GAME_KRUNKER = 1,
    KN_GAME_CS15_SOURCE = 2,
    KN_GAME_CS2_SOURCE2 = 3,
    KN_GAME_CUSTOM = 100
} kn_game_id_t;

/* Interchangeable objective / gamemode family. */
typedef enum kn_objective_type {
    KN_OBJ_FFA = 0,
    KN_OBJ_TDM = 1,
    KN_OBJ_HARDPOINT = 2,
    KN_OBJ_CTF = 3,
    KN_OBJ_BOMB = 4,
    KN_OBJ_HOSTAGE = 5,
    KN_OBJ_CUSTOM = 6
} kn_objective_type_t;

/* Movement physics model hint for Tier-1/Tier-2 planners. */
typedef enum kn_movement_model {
    KN_MOVE_BHOP_SLIDE = 0,
    KN_MOVE_COUNTER_STRAFE = 1,
    KN_MOVE_STANDARD = 2
} kn_movement_model_t;

/* Recoil / weapon accuracy model hint. */
typedef enum kn_recoil_model {
    KN_RECOIL_SIMPLE_KICK = 0,
    KN_RECOIL_SPRAY_PATTERN = 1,
    KN_RECOIL_NONE = 2
} kn_recoil_model_t;

/* Bomb / C4 lifecycle state (used when objective_type == KN_OBJ_BOMB). */
typedef enum kn_bomb_state {
    KN_BOMB_NONE = 0,
    KN_BOMB_CARRIED = 1,
    KN_BOMB_DROPPED = 2,
    KN_BOMB_PLANTED = 3,
    KN_BOMB_DEFUSING = 4,
    KN_BOMB_DEFUSED = 5,
    KN_BOMB_EXPLODED = 6
} kn_bomb_state_t;

/* Match / round lifecycle phase. */
typedef enum kn_round_phase {
    KN_PHASE_WARMUP = 0,
    KN_PHASE_FREEZETIME = 1,
    KN_PHASE_LIVE = 2,
    KN_PHASE_OVER = 3,
    KN_PHASE_MATCH_END = 4
} kn_round_phase_t;

/* Objective entity classification inside kn_world_frame_t. */
typedef enum kn_objective_kind {
    KN_OBJ_KIND_GENERIC = 0,
    KN_OBJ_KIND_BOMBSITE_A = 1,
    KN_OBJ_KIND_BOMBSITE_B = 2,
    KN_OBJ_KIND_C4 = 3,
    KN_OBJ_KIND_HARDPOINT = 4,
    KN_OBJ_KIND_FLAG = 5,
    KN_OBJ_KIND_HOSTAGE = 6
} kn_objective_kind_t;

/* Motor command button bitmask flags. */
#define KN_BTN_FIRE     (1u << 0)
#define KN_BTN_ALT_FIRE (1u << 1)
#define KN_BTN_JUMP     (1u << 2)
#define KN_BTN_CROUCH   (1u << 3)
#define KN_BTN_WALK     (1u << 4)
#define KN_BTN_RELOAD   (1u << 5)
#define KN_BTN_USE      (1u << 6)
#define KN_BTN_SCORE    (1u << 7)

/* Raycast collision mask flags. */
#define KN_RAY_MASK_WORLD   (1u << 0)
#define KN_RAY_MASK_PLAYERS (1u << 1)
#define KN_RAY_MASK_SMOKE   (1u << 2)
#define KN_RAY_MASK_ALL     (KN_RAY_MASK_WORLD | KN_RAY_MASK_PLAYERS)

/* First-class tool categories. */
typedef enum kn_tool_kind {
    TOOL_EQUIP_WEAPON = 0,
    TOOL_BUY_ITEM = 1,
    TOOL_USE_UTILITY = 2,
    TOOL_MENU_ACTION = 3,
    TOOL_SET_SETTING = 4,
    TOOL_RADIO_CALL = 5
} kn_tool_kind_t;

/* Parameter type advertised by a tool schema. */
typedef enum kn_tool_param_type {
    KN_PARAM_NONE = 0,
    KN_PARAM_INT = 1,
    KN_PARAM_FLOAT = 2,
    KN_PARAM_STRING = 3,
    KN_PARAM_VEC3 = 4
} kn_tool_param_type_t;

/* Tool spec flags. */
#define KN_TOOL_FLAG_NONE        0u
#define KN_TOOL_FLAG_INSTANT     (1u << 0)
#define KN_TOOL_FLAG_TEAM_ONLY   (1u << 1)
#define KN_TOOL_FLAG_ROUND_START (1u << 2)

/* Simple 3D vector. */
typedef struct kn_vec3 {
    float x;
    float y;
    float z;
} kn_vec3_t;

/*
 * Interchangeable gamemode and rule descriptor.
 * Any game adapter fills this structure so the unified brain adapts to
 * Krunker FFA/Hardpoint, CS 1.5/Source/CS2 Bomb/Hostage, or custom rulesets
 * without hardcoding title-specific branches.
 */
typedef struct kn_rule_set {
    uint32_t abi_version;
    int32_t game_id;            /* kn_game_id_t */
    int32_t objective_type;     /* kn_objective_type_t */
    int32_t respawn_allowed;    /* 0/1 */
    int32_t friendly_fire;      /* 0/1 */
    int32_t economy_enabled;    /* 0/1 */
    int32_t round_based;        /* 0/1 */
    int32_t round_score_us;
    int32_t round_score_them;
    int32_t rounds_to_win;
    float time_left_s;
    int32_t buy_zone_active;    /* 0/1 */
    int32_t bomb_state;         /* kn_bomb_state_t */
    int32_t movement_model;     /* kn_movement_model_t */
    int32_t recoil_model;       /* kn_recoil_model_t */
    uint32_t max_players;
    float tick_rate_hz;
    float buy_time_s;
    float bomb_timer_s;
    float respawn_delay_s;
    int32_t round_phase;        /* kn_round_phase_t */
    char mode_name[KN_MODE_NAME_LEN];
} kn_rule_set_t;

/* Engine-agnostic player snapshot. */
typedef struct kn_player_state {
    uint64_t player_uid;
    int32_t entity_id;
    int32_t team;               /* 0 = FFA/none, 1 = team A (T), 2 = team B (CT) */
    int32_t alive;              /* 0/1 */
    int32_t visible;            /* 0/1 (LOS from self if adapter provides it) */
    int32_t on_ground;          /* 0/1 */
    int32_t crouching;          /* 0/1 */
    int32_t scoped;             /* 0/1 */
    int32_t reloading;          /* 0/1 */
    int32_t has_defuse_kit;     /* 0/1 */
    int32_t has_bomb;           /* 0/1 */
    kn_vec3_t pos;
    kn_vec3_t vel;
    float yaw_rad;
    float pitch_rad;
    float hp;
    float max_hp;
    float armor;
    float max_armor;
    int32_t weapon_id;
    int32_t weapon_slot;
    int32_t ammo_clip;
    int32_t ammo_clip_max;
    int32_t ammo_reserve;
    int32_t money;
    float flash_alpha;          /* 0.0 (clear) .. 1.0 (full blind) */
    char name[KN_ENTITY_NAME_LEN];
} kn_player_state_t;

/* Engine-agnostic objective snapshot (bombsite, C4, hardpoint, flag, hostage). */
typedef struct kn_objective_state {
    int32_t obj_id;
    int32_t kind;               /* kn_objective_kind_t */
    int32_t owner_team;
    int32_t active;             /* 0/1 */
    kn_vec3_t pos;
    float radius;
    float timer_s;
} kn_objective_state_t;

/* Engine-agnostic per-tick world state snapshot. */
typedef struct kn_world_frame {
    uint64_t tick;
    double timestamp_s;
    float dt_s;
    uint64_t match_id;
    int32_t map_id;
    char map_name[KN_MAP_NAME_LEN];
    int32_t self_index;         /* index into players[], or -1 if unknown */
    uint32_t player_count;
    kn_player_state_t players[KN_MAX_PLAYERS];
    uint32_t objective_count;
    kn_objective_state_t objectives[KN_MAX_OBJECTIVES];
    int32_t round_number;
    int32_t round_phase;        /* kn_round_phase_t */
    float round_time_left_s;
    int32_t bomb_state;         /* kn_bomb_state_t */
    kn_vec3_t bomb_pos;
    float bomb_time_left_s;
    int32_t self_in_buy_zone;   /* 0/1 */
    int32_t self_money;
    uint64_t available_tools_mask;
    kn_rule_set_t rules;
} kn_world_frame_t;

/* Engine-agnostic motor/reflex command submitted to the adapter each tick. */
typedef struct kn_motor_cmd {
    float move_forward;         /* [-1.0, 1.0] */
    float move_right;           /* [-1.0, 1.0] */
    float move_up;              /* [-1.0, 1.0] */
    float yaw_rad;
    float pitch_rad;
    int32_t aim_is_delta;       /* 0 = absolute angles, 1 = delta angles */
    uint32_t buttons;           /* KN_BTN_* bitmask */
} kn_motor_cmd_t;

/* Engine-agnostic raycast / LOS result. */
typedef struct kn_raycast_hit {
    int32_t hit;                /* 0 = clear, 1 = hit */
    float fraction;             /* [0.0, 1.0] */
    float distance;
    kn_vec3_t hit_pos;
    kn_vec3_t hit_normal;
    int32_t hit_entity_id;      /* -1 for world geometry */
    int32_t hit_group;          /* 0 = generic, 1 = head, 2 = chest, etc. */
} kn_raycast_hit_t;

/* Schema descriptor for a first-class tool exposed by an adapter or tool bus. */
typedef struct kn_tool_spec {
    uint32_t tool_id;           /* 0 .. KN_MAX_TOOLS - 1 */
    int32_t kind;               /* kn_tool_kind_t */
    char name[KN_TOOL_NAME_LEN];
    char description[KN_TOOL_DESC_LEN];
    int32_t param_type;         /* kn_tool_param_type_t */
    int32_t cost;               /* economy cost (0 if free) */
    float cooldown_s;           /* minimum seconds between uses */
    int32_t requires_buy_zone;  /* 0/1 */
    int32_t requires_alive;     /* 0/1 */
    float param_min;
    float param_max;
    uint32_t flags;             /* KN_TOOL_FLAG_* bitmask */
} kn_tool_spec_t;

/* Invocation request for a first-class tool. */
typedef struct kn_tool_call {
    uint32_t tool_id;
    int32_t kind;               /* kn_tool_kind_t */
    int32_t arg_i32;
    float arg_f32;
    kn_vec3_t arg_vec3;
    char key[KN_TOOL_KEY_LEN];
    char str_val[KN_TOOL_STR_LEN];
} kn_tool_call_t;

/* Result returned by exec_tool / kn_tool_bus_dispatch. */
typedef struct kn_tool_result {
    int32_t status;             /* kn_adapter_status_t */
    int32_t cost_charged;
    float cooldown_applied_s;
    char message[KN_TOOL_DESC_LEN];
} kn_tool_result_t;

/*
 * Clean C11 function-pointer ABI implemented by every game adapter
 * (Krunker, Source Engine cs15, CS2, mock/test harness).
 */
typedef struct kn_game_adapter_vtable {
    uint32_t abi_version;
    const char *adapter_name;
    int32_t (*poll_frame)(void *ctx, kn_world_frame_t *out_frame);
    int32_t (*submit_motor)(void *ctx, const kn_motor_cmd_t *cmd);
    int32_t (*exec_tool)(void *ctx, const kn_tool_call_t *call,
                         kn_tool_result_t *out_result);
    int32_t (*raycast)(void *ctx, kn_vec3_t origin, kn_vec3_t end,
                       uint32_t mask, kn_raycast_hit_t *out_hit);
    int32_t (*get_rules)(void *ctx, kn_rule_set_t *out_rules);
    int32_t (*list_tools)(void *ctx, kn_tool_spec_t *out_specs,
                          uint32_t max_specs, uint32_t *out_count);
} kn_game_adapter_vtable_t;

/* Bound adapter instance pairing a vtable with its opaque context pointer. */
typedef struct kn_game_adapter {
    const kn_game_adapter_vtable_t *vtable;
    void *ctx;
} kn_game_adapter_t;

KN_ADAPTER_STATIC_ASSERT(KN_MAX_TOOLS <= 64u,
                         "KN_MAX_TOOLS must fit in a uint64_t availability mask");

/* --- String helpers --- */
const char *kn_adapter_status_str(int32_t status);
const char *kn_objective_type_str(int32_t objective_type);
const char *kn_tool_kind_str(int32_t kind);

/* --- Built-in rule presets --- */
void kn_rule_set_preset_krunker_ffa(kn_rule_set_t *out);
void kn_rule_set_preset_krunker_hardpoint(kn_rule_set_t *out);
void kn_rule_set_preset_cs_bomb(kn_rule_set_t *out);
void kn_rule_set_preset_cs_hostage(kn_rule_set_t *out);

/* --- Validation & safe vtable dispatch wrappers --- */
int32_t kn_rule_set_validate(const kn_rule_set_t *rules);
int32_t kn_game_adapter_validate(const kn_game_adapter_t *adapter);

int32_t kn_game_adapter_poll_frame(const kn_game_adapter_t *adapter,
                                   kn_world_frame_t *out_frame);
int32_t kn_game_adapter_submit_motor(const kn_game_adapter_t *adapter,
                                     const kn_motor_cmd_t *cmd);
int32_t kn_game_adapter_exec_tool(const kn_game_adapter_t *adapter,
                                  const kn_tool_call_t *call,
                                  kn_tool_result_t *out_result);
int32_t kn_game_adapter_raycast(const kn_game_adapter_t *adapter,
                                kn_vec3_t origin,
                                kn_vec3_t end,
                                uint32_t mask,
                                kn_raycast_hit_t *out_hit);
int32_t kn_game_adapter_get_rules(const kn_game_adapter_t *adapter,
                                  kn_rule_set_t *out_rules);
int32_t kn_game_adapter_list_tools(const kn_game_adapter_t *adapter,
                                   kn_tool_spec_t *out_specs,
                                   uint32_t max_specs,
                                   uint32_t *out_count);

#ifdef __cplusplus
} /* extern "C" */
#endif

#endif /* KN_GAME_ADAPTER_H */
