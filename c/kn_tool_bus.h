#ifndef KN_TOOL_BUS_H
#define KN_TOOL_BUS_H

/*
 * Typed First-Class Tool Registry and Dispatch Bus for KrunkBots.
 *
 * Treats every weapon switch, buy menu item, utility throw, menu action,
 * cvar/setting adjustment, and radio callout as a typed tool with:
 *   - availability bitmasks (uint64_t, up to 64 tools per bus)
 *   - per-tool cooldown enforcement
 *   - economy / funds / buy-zone / alive gating
 *   - schema introspection (struct listing + plain ASCII JSON export)
 *   - zero heap allocations
 */

#include <stddef.h>
#include <stdint.h>

#include "kn_game_adapter.h"

#ifdef __cplusplus
extern "C" {
#endif

#define KN_TOOL_BUS_MAX_TOOLS KN_MAX_TOOLS
#define KN_TOOL_MASK_ALL (~(uint64_t)0u)

/* Handler callback invoked by kn_tool_bus_dispatch after all gates pass. */
typedef int32_t (*kn_tool_handler_fn)(void *user_ctx,
                                      const kn_tool_spec_t *spec,
                                      const kn_tool_call_t *call,
                                      kn_tool_result_t *out_result);

/* Runtime state snapshot used to evaluate tool availability and gating. */
typedef struct kn_tool_bus_ctx {
    double now_s;
    int32_t alive;
    int32_t in_buy_zone;
    int32_t economy_enabled;
    int32_t money;
    uint64_t allow_mask; /* set to KN_TOOL_MASK_ALL for no external restriction */
} kn_tool_bus_ctx_t;

typedef struct kn_tool_slot {
    kn_tool_spec_t spec;
    kn_tool_handler_fn handler;
    void *user_ctx;
    int32_t registered;
    int32_t enabled;
    double last_used_s;
    uint64_t exec_count;
} kn_tool_slot_t;

typedef struct kn_tool_bus {
    kn_tool_slot_t slots[KN_TOOL_BUS_MAX_TOOLS];
    uint32_t count;
    uint64_t registered_mask;
    uint64_t enabled_mask;
} kn_tool_bus_t;

/* Initialize an empty tool bus (zero heap allocations). */
void kn_tool_bus_init(kn_tool_bus_t *bus);

/* Clear all cooldown timestamps (e.g. on round start / respawn). */
void kn_tool_bus_reset_cooldowns(kn_tool_bus_t *bus);

/* Populate a kn_tool_bus_ctx_t from a kn_world_frame_t snapshot. */
void kn_tool_bus_ctx_from_frame(const kn_world_frame_t *frame,
                                kn_tool_bus_ctx_t *out_ctx);

/* Register a tool at spec->tool_id (must be < KN_TOOL_BUS_MAX_TOOLS). */
int32_t kn_tool_bus_register(kn_tool_bus_t *bus,
                             const kn_tool_spec_t *spec,
                             kn_tool_handler_fn handler,
                             void *user_ctx);

/* Enable or disable a registered tool dynamically. */
int32_t kn_tool_bus_set_enabled(kn_tool_bus_t *bus,
                                uint32_t tool_id,
                                int32_t enabled);

/* Lookup registered tool schemas. */
const kn_tool_spec_t *kn_tool_bus_find_by_id(const kn_tool_bus_t *bus,
                                             uint32_t tool_id);
const kn_tool_spec_t *kn_tool_bus_find_by_name(const kn_tool_bus_t *bus,
                                               const char *name);

/* Enumerate registered tool schemas (all or filtered by kn_tool_kind_t). */
uint32_t kn_tool_bus_list(const kn_tool_bus_t *bus,
                          kn_tool_spec_t *out_specs,
                          uint32_t max_specs);
uint32_t kn_tool_bus_list_by_kind(const kn_tool_bus_t *bus,
                                  int32_t kind,
                                  kn_tool_spec_t *out_specs,
                                  uint32_t max_specs);

/* Compute the bitmask of tools currently executable under ctx. */
uint64_t kn_tool_bus_availability_mask(const kn_tool_bus_t *bus,
                                       const kn_tool_bus_ctx_t *ctx);

/*
 * Check if tool_id can execute right now under ctx.
 * Returns KN_ADAPTER_OK or the specific gating error (KN_ADAPTER_ERR_COOLDOWN,
 * KN_ADAPTER_ERR_INSUFFICIENT_FUNDS, KN_ADAPTER_ERR_UNAVAILABLE, etc.).
 * If out_cooldown_remaining_s != NULL, writes remaining cooldown seconds (0 if ready).
 */
int32_t kn_tool_bus_can_exec(const kn_tool_bus_t *bus,
                             uint32_t tool_id,
                             const kn_tool_bus_ctx_t *ctx,
                             float *out_cooldown_remaining_s);

/*
 * Validate gates, invoke the tool's handler, update cooldown timestamp and
 * execution counter on success, and populate out_result (if non-NULL).
 */
int32_t kn_tool_bus_dispatch(kn_tool_bus_t *bus,
                             const kn_tool_bus_ctx_t *ctx,
                             const kn_tool_call_t *call,
                             kn_tool_result_t *out_result);

/*
 * Serialize registered tool schemas as plain ASCII JSON into out_buf.
 * Returns KN_ADAPTER_OK on success or KN_ADAPTER_ERR_CAPACITY if out_cap is too small.
 */
int32_t kn_tool_bus_describe_json(const kn_tool_bus_t *bus,
                                  char *out_buf,
                                  size_t out_cap,
                                  size_t *out_len);

#ifdef __cplusplus
} /* extern "C" */
#endif

#endif /* KN_TOOL_BUS_H */
