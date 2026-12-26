#ifndef KN_EXPLORE_H
#define KN_EXPLORE_H

/*
 * kn_explore.h - C11 Krunker 38-Mode Enumeration, Map Coverage Grid,
 * and Exploration / Per-Mode Objective Handler API.
 *
 * Authoritative Mode ID Sources:
 *   - /home/dev/src/KrunkNative/shared/include/modes.h (MODE_ID_FFA=0 .. MODE_ID_CANDY=37, MODE_COUNT=38)
 *   - /home/dev/src/KrunkNative/shared/src/modes/modes.c
 *   - /home/dev/src/krunkbots/docs/modes_matrix.md
 *   - /var/tmp/krunk-data/gamelist_now.json
 *
 * Plain ASCII only. Zero Python.
 */

#include <stdbool.h>
#include <stdint.h>

#define KN_NUM_MODES 38
#define KN_RESERVED_RANKED_MODE_ID 38

typedef enum {
    KN_CAT_COMPETITIVE = 0,
    KN_CAT_NON_COMPETITIVE = 1
} kn_mode_category;

typedef enum {
    KN_OBJ_DEATHMATCH = 0,     /* 0:ffa, 1:tdm, 13:clas, 26:sdm, 27:krank, 33:chs, 34:bhffa, 36:imp */
    KN_OBJ_ZONE_HILL,          /* 2:point, 16:king */
    KN_OBJ_FLAG_CARRY,         /* 3:ctf, 24:blitz, 28:tdf, 30:car */
    KN_OBJ_SPEEDRUN_CP,        /* 4:bhop, 7:race */
    KN_OBJ_HIDE_PROP,          /* 5:hide, 11:prop */
    KN_OBJ_INFECT_STALK,       /* 6:infect, 15:stalk */
    KN_OBJ_SURVIVAL_PICKUP,    /* 8:lms, 17:oinc, 31:aon, 32:md */
    KN_OBJ_SOCIAL_EXPLORE,     /* 9:simon, 18:trade */
    KN_OBJ_WEAPON_CYCLE,       /* 10:gun, 21:shrp */
    KN_OBJ_PVE_BOSS_WAVE,      /* 12:boss, 23:raid, 35:zom */
    KN_OBJ_TAG_DEPOSIT,        /* 14:depo, 19:kc, 29:depoffa */
    KN_OBJ_BOMB_DEFUSE,        /* 20:def */
    KN_OBJ_STEALTH_DEDUCTION,  /* 22:trai */
    KN_OBJ_MULTI_DOMINATION,   /* 25:dom */
    KN_OBJ_CANDY_HEIST         /* 37:candy */
} kn_obj_handler_kind;

typedef struct {
    uint32_t mode_id;
    const char *key;
    const char *display_name;
    kn_mode_category category;
    kn_obj_handler_kind handler;
    bool has_teams;
    bool allow_weapons;
    bool allow_sliding;
    uint32_t round_sec;
    uint32_t default_map_index; /* 0..6 into map_geometry */
} kn_mode_spec;

static const kn_mode_spec KN_MODES[KN_NUM_MODES] = {
    {  0, "ffa",     "Free for All",       KN_CAT_COMPETITIVE,     KN_OBJ_DEATHMATCH,        false, true,  true,  240, 0 },
    {  1, "tdm",     "Team Deathmatch",    KN_CAT_COMPETITIVE,     KN_OBJ_DEATHMATCH,        true,  true,  true,  240, 1 },
    {  2, "point",   "Hardpoint",          KN_CAT_COMPETITIVE,     KN_OBJ_ZONE_HILL,         true,  true,  true,  240, 3 },
    {  3, "ctf",     "Capture the Flag",   KN_CAT_COMPETITIVE,     KN_OBJ_FLAG_CARRY,        true,  true,  true,  240, 1 },
    {  4, "bhop",    "Parkour",            KN_CAT_NON_COMPETITIVE, KN_OBJ_SPEEDRUN_CP,       false, false, true,  240, 2 },
    {  5, "hide",    "Hide & Seek",        KN_CAT_NON_COMPETITIVE, KN_OBJ_HIDE_PROP,         true,  false, true,  240, 4 },
    {  6, "infect",  "Infected",           KN_CAT_NON_COMPETITIVE, KN_OBJ_INFECT_STALK,      true,  true,  true,  240, 0 },
    {  7, "race",    "Race",               KN_CAT_NON_COMPETITIVE, KN_OBJ_SPEEDRUN_CP,       false, false, true,  240, 6 },
    {  8, "lms",     "Last Man Standing",  KN_CAT_NON_COMPETITIVE, KN_OBJ_SURVIVAL_PICKUP,   true,  true,  true,  300, 2 },
    {  9, "simon",   "Simon Says",         KN_CAT_NON_COMPETITIVE, KN_OBJ_SOCIAL_EXPLORE,    true,  false, true,  240, 1 },
    { 10, "gun",     "Gun Game",           KN_CAT_NON_COMPETITIVE, KN_OBJ_WEAPON_CYCLE,      false, true,  true,  240, 5 },
    { 11, "prop",    "Prop Hunt",          KN_CAT_NON_COMPETITIVE, KN_OBJ_HIDE_PROP,         true,  false, false, 240, 1 },
    { 12, "boss",    "Boss Hunt",          KN_CAT_NON_COMPETITIVE, KN_OBJ_PVE_BOSS_WAVE,     true,  true,  true,  240, 6 },
    { 13, "clas",    "Classic FFA",        KN_CAT_NON_COMPETITIVE, KN_OBJ_DEATHMATCH,        false, true,  false, 240, 0 },
    { 14, "depo",    "Deposit",            KN_CAT_COMPETITIVE,     KN_OBJ_TAG_DEPOSIT,       true,  true,  true,  240, 2 },
    { 15, "stalk",   "Stalker",            KN_CAT_NON_COMPETITIVE, KN_OBJ_INFECT_STALK,      true,  true,  true,  240, 4 },
    { 16, "king",    "King of the Hill",   KN_CAT_COMPETITIVE,     KN_OBJ_ZONE_HILL,         false, true,  true,  240, 3 },
    { 17, "oinc",    "One in the Chamber", KN_CAT_NON_COMPETITIVE, KN_OBJ_SURVIVAL_PICKUP,   false, true,  true,  240, 5 },
    { 18, "trade",   "Trade",              KN_CAT_NON_COMPETITIVE, KN_OBJ_SOCIAL_EXPLORE,    false, false, true,  240, 1 },
    { 19, "kc",      "Kill Confirmed",     KN_CAT_COMPETITIVE,     KN_OBJ_TAG_DEPOSIT,       true,  true,  true,  240, 0 },
    { 20, "def",     "Defuse",             KN_CAT_COMPETITIVE,     KN_OBJ_BOMB_DEFUSE,       true,  true,  false, 240, 2 },
    { 21, "shrp",    "Sharp Shooter",      KN_CAT_NON_COMPETITIVE, KN_OBJ_WEAPON_CYCLE,      false, true,  true,  240, 3 },
    { 22, "trai",    "Traitor",            KN_CAT_NON_COMPETITIVE, KN_OBJ_STEALTH_DEDUCTION, true,  true,  true,  240, 4 },
    { 23, "raid",    "Raid",               KN_CAT_NON_COMPETITIVE, KN_OBJ_PVE_BOSS_WAVE,     false, true,  true, 1500, 6 },
    { 24, "blitz",   "Blitz",              KN_CAT_COMPETITIVE,     KN_OBJ_FLAG_CARRY,        true,  true,  true,  240, 5 },
    { 25, "dom",     "Domination",         KN_CAT_COMPETITIVE,     KN_OBJ_MULTI_DOMINATION,  true,  true,  true,  240, 6 },
    { 26, "sdm",     "Squad Deathmatch",   KN_CAT_COMPETITIVE,     KN_OBJ_DEATHMATCH,        true,  true,  true,  240, 3 },
    { 27, "krank",   "Kranked FFA",        KN_CAT_NON_COMPETITIVE, KN_OBJ_DEATHMATCH,        false, true,  true,  240, 5 },
    { 28, "tdf",     "Team Defender",      KN_CAT_COMPETITIVE,     KN_OBJ_FLAG_CARRY,        true,  true,  true,  240, 4 },
    { 29, "depoffa", "Deposit FFA",        KN_CAT_NON_COMPETITIVE, KN_OBJ_TAG_DEPOSIT,       false, true,  true,  240, 2 },
    { 30, "car",     "Carrier",            KN_CAT_NON_COMPETITIVE, KN_OBJ_FLAG_CARRY,        false, true,  true,  240, 0 },
    { 31, "aon",     "All or Nothing",     KN_CAT_NON_COMPETITIVE, KN_OBJ_SURVIVAL_PICKUP,   false, true,  true,  240, 5 },
    { 32, "md",      "Mag Dump",           KN_CAT_NON_COMPETITIVE, KN_OBJ_SURVIVAL_PICKUP,   false, true,  true,  240, 6 },
    { 33, "chs",     "Chaos Snipers",      KN_CAT_NON_COMPETITIVE, KN_OBJ_DEATHMATCH,        false, true,  true,  240, 3 },
    { 34, "bhffa",   "Bighead FFA",        KN_CAT_NON_COMPETITIVE, KN_OBJ_DEATHMATCH,        false, true,  true,  240, 1 },
    { 35, "zom",     "Zombies",            KN_CAT_NON_COMPETITIVE, KN_OBJ_PVE_BOSS_WAVE,     false, true,  false, 240, 4 },
    { 36, "imp",     "Impulsed",           KN_CAT_NON_COMPETITIVE, KN_OBJ_DEATHMATCH,        false, true,  true,  240, 2 },
    { 37, "candy",   "Candy Heist",        KN_CAT_NON_COMPETITIVE, KN_OBJ_CANDY_HEIST,       false, true,  true,  360, 0 }
};

typedef struct {
    uint32_t mode_id;
    char mode_key[16];
    char display_name[32];
    char category[20];
    char map_slug[32];
    uint32_t episodes;
    uint32_t samples;            /* emitted KRDEMO1 frames */
    uint32_t rows;               /* emitted JSONL rows */
    uint32_t traversable_cells;
    uint32_t visited_cells_union;
    double mean_coverage_pct;
    double union_coverage_pct;
    double obj_completion_pct;
    uint32_t obj_completed;
    uint32_t obj_attempted;
} kn_mode_eval_result;

#endif /* KN_EXPLORE_H */
