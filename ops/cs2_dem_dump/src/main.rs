#![recursion_limit = "256"]
use ahash::AHashMap;
use parser::first_pass::parser_settings::{
    create_mmap, rm_user_friendly_names, FirstPassParser, ParserInputs,
};
use parser::parse_demo::{Parser, ParsingMode};
use parser::second_pass::parser_settings::create_huffman_lookup_table;
use parser::second_pass::variants::{VarVec, Variant};
use serde::Serialize;
use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::f64::consts::PI;
use std::fs::File;
use std::io::{BufWriter, Read, Write};
use std::path::PathBuf;
use std::process::ExitCode;
use std::time::{SystemTime, UNIX_EPOCH};

const PBDEMS2_MAGIC: &[u8; 8] = b"PBDEMS2\0";

#[derive(Default, Serialize)]
struct PlayerStats {
    steamid: String,
    name: String,
    team: String,
    kills: i64,
    deaths: i64,
    headshots: i64,
    damage: i64,
    opening_duels_won: i64,
    opening_duels_lost: i64,
    clutches_won: i64,
    clutches_attempted: i64,
    rounds_played: i64,
    rounds_won: i64,
}

#[derive(Default, Serialize)]
struct TeamStats {
    team: String,
    kills: i64,
    deaths: i64,
    headshots: i64,
    damage: i64,
    opening_duels_won: i64,
    rounds_played: i64,
    rounds_won: i64,
}

#[derive(Serialize)]
struct MatchStats {
    match_id: String,
    map_name: String,
    patch_version: String,
    rounds_count: usize,
    ticks_emitted: usize,
    players: BTreeMap<String, PlayerStats>,
    teams: BTreeMap<String, TeamStats>,
}

#[inline]
fn wrap_pi(angle: f64) -> f64 {
    let two_pi = 2.0 * PI;
    let mut a = (angle + PI) % two_pi;
    if a < 0.0 {
        a += two_pi;
    }
    a - PI
}

fn weapon_class_and_range(wname: &str) -> (f64, f64) {
    let w = wname.to_ascii_lowercase();
    for t in ["awp", "ssg 08", "scar-20", "g3sg1"] {
        if w.contains(t) {
            return (0.75, 220.0);
        }
    }
    for t in ["ak-47", "ak47", "m4a4", "m4a1", "aug", "sg 553", "famas", "galil"] {
        if w.contains(t) {
            return (0.25, 140.0);
        }
    }
    for t in ["mp9", "mac-10", "mp7", "mp5", "ump-45", "p90", "pp-bizon"] {
        if w.contains(t) {
            return (0.50, 80.0);
        }
    }
    for t in [
        "glock", "usp", "p2000", "p250", "five-seven", "tec-9", "cz75", "deagle",
        "desert eagle", "dual", "r8",
    ] {
        if w.contains(t) {
            return (0.10, 70.0);
        }
    }
    (0.0, 40.0)
}

fn col_len(v: &VarVec) -> usize {
    match v {
        VarVec::I32(x) => x.len(),
        VarVec::F32(x) => x.len(),
        VarVec::U32(x) => x.len(),
        VarVec::U64(x) => x.len(),
        VarVec::Bool(x) => x.len(),
        VarVec::String(x) => x.len(),
        _ => 0,
    }
}

fn get_i32(cols: &HashMap<String, &VarVec>, name: &str, idx: usize, def: i32) -> i32 {
    match cols.get(name) {
        Some(VarVec::I32(v)) => v.get(idx).and_then(|x| *x).unwrap_or(def),
        Some(VarVec::U32(v)) => v.get(idx).and_then(|x| *x).map(|x| x as i32).unwrap_or(def),
        Some(VarVec::F32(v)) => v.get(idx).and_then(|x| *x).map(|x| x as i32).unwrap_or(def),
        _ => def,
    }
}

fn get_f64(cols: &HashMap<String, &VarVec>, name: &str, idx: usize, def: f64) -> f64 {
    let val = match cols.get(name) {
        Some(VarVec::F32(v)) => v.get(idx).and_then(|x| *x).map(|x| x as f64).unwrap_or(def),
        Some(VarVec::I32(v)) => v.get(idx).and_then(|x| *x).map(|x| x as f64).unwrap_or(def),
        Some(VarVec::U32(v)) => v.get(idx).and_then(|x| *x).map(|x| x as f64).unwrap_or(def),
        _ => def,
    };
    if val.is_finite() { val } else { def }
}

fn get_bool(cols: &HashMap<String, &VarVec>, name: &str, idx: usize, def: bool) -> bool {
    match cols.get(name) {
        Some(VarVec::Bool(v)) => v.get(idx).and_then(|x| *x).unwrap_or(def),
        Some(VarVec::I32(v)) => v.get(idx).and_then(|x| *x).map(|x| x != 0).unwrap_or(def),
        _ => def,
    }
}

fn get_str(cols: &HashMap<String, &VarVec>, name: &str, idx: usize) -> String {
    match cols.get(name) {
        Some(VarVec::String(v)) => v.get(idx).and_then(|x| x.clone()).unwrap_or_default(),
        Some(VarVec::U64(v)) => v.get(idx).and_then(|x| *x).map(|x| x.to_string()).unwrap_or_default(),
        _ => String::new(),
    }
}

fn get_u64_sid(cols: &HashMap<String, &VarVec>, name: &str, idx: usize) -> String {
    match cols.get(name) {
        Some(VarVec::U64(v)) => v.get(idx).and_then(|x| *x).map(|x| x.to_string()).unwrap_or_default(),
        Some(VarVec::String(v)) => v.get(idx).and_then(|x| x.clone()).unwrap_or_default(),
        _ => String::new(),
    }
}

fn variant_to_string(v: &Option<Variant>) -> String {
    match v {
        Some(Variant::String(s)) => s.clone(),
        Some(Variant::U64(u)) => u.to_string(),
        Some(Variant::I32(i)) => i.to_string(),
        Some(Variant::U32(u)) => u.to_string(),
        Some(Variant::Bool(b)) => b.to_string(),
        _ => String::new(),
    }
}

fn variant_to_i64(v: &Option<Variant>) -> i64 {
    match v {
        Some(Variant::I32(i)) => *i as i64,
        Some(Variant::U32(u)) => *u as i64,
        Some(Variant::U64(u)) => *u as i64,
        Some(Variant::F32(f)) => *f as i64,
        Some(Variant::Bool(b)) => if *b { 1 } else { 0 },
        Some(Variant::String(s)) => s.parse::<i64>().unwrap_or(0),
        _ => 0,
    }
}

fn variant_to_bool(v: &Option<Variant>) -> bool {
    match v {
        Some(Variant::Bool(b)) => *b,
        Some(Variant::I32(i)) => *i != 0,
        Some(Variant::U32(u)) => *u != 0,
        _ => false,
    }
}

fn round3(v: f64) -> f64 {
    (v * 1000.0).round() / 1000.0
}

fn round5(v: f64) -> f64 {
    (v * 100000.0).round() / 100000.0
}

struct TickPlayer {
    sid: String,
    pid: i32,
    team: i32,
    round: i32,
    pos: [f64; 3],
    vel: [f64; 3],
    yaw: f64,
    pitch: f64,
    hp: f64,
    on_ground: bool,
    crouch: f64,
    mask: i32,
    weapon: String,
}

fn run() -> Result<(), String> {
    let mut args = std::env::args().skip(1);
    let mut input = PathBuf::new();
    let mut match_id = String::new();
    let mut source_tag = String::from("cs2_hf");
    let mut out_jsonl = PathBuf::new();
    let mut out_stats = PathBuf::new();
    let mut tick_stride: i32 = 4;
    let mut max_frames: usize = 25000;

    while let Some(a) = args.next() {
        match a.as_str() {
            "--input" => input = PathBuf::from(args.next().ok_or("missing --input")?),
            "--match-id" => match_id = args.next().ok_or("missing --match-id")?,
            "--source" => source_tag = args.next().ok_or("missing --source")?,
            "--out-jsonl" => out_jsonl = PathBuf::from(args.next().ok_or("missing --out-jsonl")?),
            "--out-stats" => out_stats = PathBuf::from(args.next().ok_or("missing --out-stats")?),
            "--tick-stride" => tick_stride = args.next().ok_or("missing --tick-stride")?.parse().unwrap_or(4).max(1),
            "--max-frames" => max_frames = args.next().ok_or("missing --max-frames")?.parse().unwrap_or(25000).max(100),
            _ => {}
        }
    }
    if input.as_os_str().is_empty() || out_jsonl.as_os_str().is_empty() || out_stats.as_os_str().is_empty() {
        return Err("Usage: cs2-dem-dump --input <dem> --match-id <id> --source <tag> --out-jsonl <path> --out-stats <path>".into());
    }
    if match_id.is_empty() {
        match_id = input.file_name().unwrap_or_default().to_string_lossy().to_string();
    }

    let mut hdr = [0u8; 8];
    File::open(&input)
        .and_then(|mut f| f.read_exact(&mut hdr))
        .map_err(|e| format!("read magic failed: {e}"))?;
    if &hdr != PBDEMS2_MAGIC {
        return Err(format!("not a CS2 PBDEMS2 demo: {:?}", hdr));
    }

    let mmap = create_mmap(input.to_string_lossy().to_string())
        .map_err(|e| format!("create_mmap failed: {e}"))?;
    let huf = create_huffman_lookup_table();

    let header_settings = ParserInputs {
        real_name_to_og_name: AHashMap::default(),
        wanted_players: vec![],
        wanted_player_props: vec![],
        wanted_other_props: vec![],
        wanted_prop_states: AHashMap::default(),
        wanted_events: vec![],
        parse_ents: false,
        wanted_ticks: vec![],
        parse_projectiles: false,
        parse_grenades: false,
        parse_weapons: false,
        only_header: true,
        list_props: false,
        only_convars: false,
        huffman_lookup_table: &huf,
        order_by_steamid: false,
        fallback_bytes: None,
    };
    let mut hp = FirstPassParser::new(&header_settings);
    let header_map = hp.parse_header_only(&mmap).map_err(|e| format!("header failed: {e}"))?;
    let map_name = header_map.get("map_name").cloned().unwrap_or_else(|| "unknown".into());
    let patch_version = header_map.get("patch_version").cloned().unwrap_or_default();

    // Pass 1: events for player/team aggregates
    let ev_settings = ParserInputs {
        real_name_to_og_name: AHashMap::default(),
        wanted_players: vec![],
        wanted_player_props: vec![],
        wanted_other_props: vec![],
        wanted_events: vec!["player_death".into(), "player_hurt".into(), "round_end".into()],
        wanted_prop_states: AHashMap::default(),
        parse_ents: true,
        wanted_ticks: vec![],
        parse_projectiles: false,
        parse_grenades: false,
        parse_weapons: false,
        only_header: true,
        list_props: false,
        only_convars: false,
        huffman_lookup_table: &huf,
        order_by_steamid: false,
        fallback_bytes: None,
    };
    let mut ep = Parser::new(ev_settings, ParsingMode::Normal);
    let ev_out = ep.parse_demo(&mmap).map_err(|e| format!("events failed: {e}"))?;

    // Pass 2: player tick trajectories
    let wanted_props: Vec<String> = [
        "X", "Y", "Z", "velocity_X", "velocity_Y", "velocity_Z",
        "pitch", "yaw", "health", "team_num", "team_clan_name",
        "is_alive", "is_airborne",
        "FIRE", "FORWARD", "BACK", "LEFT", "RIGHT", "JUMP", "DUCK", "ZOOM",
        "active_weapon_name", "total_rounds_played", "is_freeze_period", "is_warmup_period",
    ]
    .iter()
    .map(|s| (*s).to_string())
    .collect();
    let real_props = rm_user_friendly_names(&wanted_props).map_err(|e| format!("props: {e}"))?;
    let mut r2o = AHashMap::default();
    for (r, f) in real_props.iter().zip(&wanted_props) {
        r2o.insert(r.clone(), f.clone());
    }
    let tk_settings = ParserInputs {
        real_name_to_og_name: r2o,
        wanted_players: vec![],
        wanted_player_props: real_props,
        wanted_other_props: vec![],
        wanted_events: vec![],
        wanted_prop_states: AHashMap::default(),
        parse_ents: true,
        wanted_ticks: vec![],
        parse_projectiles: false,
        parse_grenades: false,
        parse_weapons: false,
        only_header: true,
        list_props: false,
        only_convars: false,
        huffman_lookup_table: &huf,
        order_by_steamid: false,
        fallback_bytes: None,
    };
    let mut tp = Parser::new(tk_settings, ParsingMode::Normal);
    let tk_out = tp.parse_demo(&mmap).map_err(|e| format!("ticks failed: {e}"))?;

    let mut cols: HashMap<String, &VarVec> = HashMap::new();
    for pi in &tk_out.prop_controller.prop_infos {
        if let Some(Some(data)) = tk_out.df.get(&pi.id).map(|c| c.data.as_ref()) {
            cols.insert(pi.prop_friendly_name.clone(), data);
        }
    }
    let raw_rows = cols.get("tick").map(|c| col_len(c)).unwrap_or(0);
    if raw_rows == 0 {
        return Err("0 tick rows".into());
    }

    // Collect player names, teams, live ticks
    let mut player_names: HashMap<String, String> = HashMap::new();
    let mut player_team: HashMap<String, String> = HashMap::new();
    let mut rounds_seen: BTreeSet<i32> = BTreeSet::new();
    let mut live_indices: Vec<usize> = Vec::new();
    let mut all_alive_indices: Vec<usize> = Vec::new();

    for i in 0..raw_rows {
        let sid = get_u64_sid(&cols, "steamid", i);
        if sid.is_empty() || sid == "0" {
            continue;
        }
        if i % 64 == 0 {
            let nm = get_str(&cols, "name", i);
            if !nm.is_empty() {
                player_names.insert(sid.clone(), nm);
            }
            let tn = get_str(&cols, "team_clan_name", i);
            if !tn.trim().is_empty() {
                player_team.insert(sid.clone(), tn.trim().to_string());
            }
        }
        if !get_bool(&cols, "is_alive", i, false) {
            continue;
        }
        let tnum = get_i32(&cols, "team_num", i, 0);
        if tnum != 2 && tnum != 3 {
            continue;
        }
        all_alive_indices.push(i);
        if !get_bool(&cols, "is_warmup_period", i, false)
            && !get_bool(&cols, "is_freeze_period", i, false)
        {
            live_indices.push(i);
            rounds_seen.insert(get_i32(&cols, "total_rounds_played", i, 0));
        }
    }
    if live_indices.is_empty() {
        live_indices = all_alive_indices;
    }

    // Aggregate combat events
    let mut players: BTreeMap<String, PlayerStats> = BTreeMap::new();
    let mut teams: BTreeMap<String, TeamStats> = BTreeMap::new();
    for ev in &ev_out.game_events {
        let field = |k: &str| ev.fields.iter().find(|f| f.name == k).map(|f| &f.data);
        match ev.name.as_str() {
            "player_death" => {
                let att = field("attacker_steamid").map(variant_to_string).unwrap_or_default();
                let vic = field("user_steamid").map(variant_to_string).unwrap_or_default();
                let hs = field("headshot").map(variant_to_bool).unwrap_or(false);
                if !att.is_empty() && att != "0" && att != vic {
                    let ps = players.entry(att.clone()).or_insert_with(|| PlayerStats {
                        steamid: att.clone(),
                        name: player_names.get(&att).cloned().unwrap_or_else(|| att.clone()),
                        team: player_team.get(&att).cloned().unwrap_or_default(),
                        ..Default::default()
                    });
                    ps.kills += 1;
                    if hs { ps.headshots += 1; }
                    if !ps.team.is_empty() {
                        let ts = teams.entry(ps.team.clone()).or_insert_with(|| TeamStats {
                            team: ps.team.clone(), ..Default::default()
                        });
                        ts.kills += 1;
                        if hs { ts.headshots += 1; }
                    }
                }
                if !vic.is_empty() && vic != "0" {
                    let ps = players.entry(vic.clone()).or_insert_with(|| PlayerStats {
                        steamid: vic.clone(),
                        name: player_names.get(&vic).cloned().unwrap_or_else(|| vic.clone()),
                        team: player_team.get(&vic).cloned().unwrap_or_default(),
                        ..Default::default()
                    });
                    ps.deaths += 1;
                    if !ps.team.is_empty() {
                        let ts = teams.entry(ps.team.clone()).or_insert_with(|| TeamStats {
                            team: ps.team.clone(), ..Default::default()
                        });
                        ts.deaths += 1;
                    }
                }
            }
            "player_hurt" => {
                let att = field("attacker_steamid").map(variant_to_string).unwrap_or_default();
                let vic = field("user_steamid").map(variant_to_string).unwrap_or_default();
                let dmg = field("dmg_health").map(variant_to_i64).unwrap_or(0).clamp(0, 100);
                if !att.is_empty() && att != "0" && att != vic && dmg > 0 {
                    let ps = players.entry(att.clone()).or_insert_with(|| PlayerStats {
                        steamid: att.clone(),
                        name: player_names.get(&att).cloned().unwrap_or_else(|| att.clone()),
                        team: player_team.get(&att).cloned().unwrap_or_default(),
                        ..Default::default()
                    });
                    ps.damage += dmg;
                    if !ps.team.is_empty() {
                        let ts = teams.entry(ps.team.clone()).or_insert_with(|| TeamStats {
                            team: ps.team.clone(), ..Default::default()
                        });
                        ts.damage += dmg;
                    }
                }
            }
            _ => {}
        }
    }

    // Subsample unique ticks by tick_stride and cap to max_frames / 8
    let mut uniq_ticks: Vec<i32> = live_indices.iter().map(|&i| get_i32(&cols, "tick", i, 0)).collect();
    uniq_ticks.sort_unstable();
    uniq_ticks.dedup();
    let mut sampled: Vec<i32> = uniq_ticks.into_iter().step_by(tick_stride as usize).collect();
    let max_ticks = (max_frames / 8).max(1);
    if sampled.len() > max_ticks {
        let n = sampled.len();
        sampled = (0..max_ticks)
            .map(|k| sampled[k * (n - 1) / (max_ticks - 1).max(1)])
            .collect();
    }
    let sampled_set: BTreeSet<i32> = sampled.into_iter().collect();

    // Assign stable player_id per sorted steamid
    let mut sids_sorted: BTreeSet<String> = BTreeSet::new();
    let mut by_tick: BTreeMap<i32, Vec<usize>> = BTreeMap::new();
    for &i in &live_indices {
        let tk = get_i32(&cols, "tick", i, 0);
        if sampled_set.contains(&tk) {
            let sid = get_u64_sid(&cols, "steamid", i);
            sids_sorted.insert(sid);
            by_tick.entry(tk).or_default().push(i);
        }
    }
    let sid_to_pid: HashMap<String, i32> = sids_sorted
        .into_iter()
        .enumerate()
        .map(|(idx, s)| (s, (idx + 1) as i32))
        .collect();

    let mut fout = BufWriter::new(File::create(&out_jsonl).map_err(|e| format!("create jsonl: {e}"))?);
    let dt_ms = ((1000.0 * tick_stride as f64 / 64.0) * 100.0).round() / 100.0;
    let tick_hz = ((64.0 / tick_stride as f64) * 100.0).round() / 100.0;
    let base_epoch_ms = SystemTime::now().duration_since(UNIX_EPOCH).unwrap_or_default().as_millis() as i64;
    let mut seq_by_ep: HashMap<(i32, i32), i64> = HashMap::new();
    let mut emitted_rows = 0usize;

    for (tk, idxs) in by_tick {
        let mut tplayers: Vec<TickPlayer> = Vec::with_capacity(idxs.len());
        for i in idxs {
            let sid = get_u64_sid(&cols, "steamid", i);
            let Some(&pid) = sid_to_pid.get(&sid) else { continue };
            let team = get_i32(&cols, "team_num", i, 0);
            if team != 2 && team != 3 { continue; }
            let px = round3(get_f64(&cols, "X", i, 0.0) / 20.0);
            let py = round3(get_f64(&cols, "Z", i, 0.0) / 20.0);
            let pz = round3(get_f64(&cols, "Y", i, 0.0) / 20.0);
            let vx = round3(get_f64(&cols, "velocity_X", i, 0.0) / 10.0);
            let vy = round3(get_f64(&cols, "velocity_Z", i, 0.0) / 10.0);
            let vz = round3(get_f64(&cols, "velocity_Y", i, 0.0) / 10.0);
            let yaw = round5(get_f64(&cols, "yaw", i, 0.0).to_radians());
            let pitch = round5((-get_f64(&cols, "pitch", i, 0.0)).to_radians());
            let hp = get_f64(&cols, "health", i, 100.0).clamp(0.0, 100.0);
            let rnd = get_i32(&cols, "total_rounds_played", i, 0);
            let weapon = get_str(&cols, "active_weapon_name", i);
            let on_ground = !get_bool(&cols, "is_airborne", i, false);
            let duck = get_bool(&cols, "DUCK", i, false);
            let mut mask = 0i32;
            if get_bool(&cols, "FORWARD", i, false) { mask |= 0x0001; }
            if get_bool(&cols, "BACK", i, false)    { mask |= 0x0002; }
            if get_bool(&cols, "LEFT", i, false)    { mask |= 0x0004; }
            if get_bool(&cols, "RIGHT", i, false)   { mask |= 0x0008; }
            if get_bool(&cols, "JUMP", i, false)    { mask |= 0x0010; }
            if duck                                  { mask |= 0x0020; }
            if get_bool(&cols, "FIRE", i, false)    { mask |= 0x0040; }
            if get_bool(&cols, "ZOOM", i, false)    { mask |= 0x0100; }
            tplayers.push(TickPlayer {
                sid, pid, team, round: rnd,
                pos: [px, py, pz], vel: [vx, vy, vz],
                yaw, pitch, hp, on_ground, crouch: if duck { 1.0 } else { 0.0 },
                mask, weapon,
            });
        }
        tplayers.sort_by_key(|p| p.pid);
        for p in &tplayers {
            let mut best: Option<(&TickPlayer, f64, f64, f64, f64)> = None;
            let mut best_d2 = 1e18f64;
            for q in &tplayers {
                if q.team == p.team { continue; }
                let dx = q.pos[0] - p.pos[0];
                let dy = q.pos[1] - p.pos[1];
                let dz = q.pos[2] - p.pos[2];
                let d2 = dx * dx + dy * dy + dz * dz;
                if d2 < best_d2 {
                    best_d2 = d2;
                    best = Some((q, dx, dy, dz, d2.sqrt()));
                }
            }
            let (has_enemy, enemy_los, erp, erv, edist, eyaw, epitch, ehp) = if let Some((q, dx, dy, dz, dist)) = best {
                let horiz = dx.hypot(dz).max(1e-4);
                let ty = dz.atan2(dx);
                let tp = dy.atan2(horiz);
                let ye = round5(wrap_pi(ty - p.yaw));
                let pe = round5((tp - p.pitch).clamp(-PI / 2.0, PI / 2.0));
                let los = if ye.abs() <= 0.785 && dist <= 80.0 { 1.0 } else { 0.0 };
                (
                    1.0, los,
                    [round3(dx), round3(dy), round3(dz)],
                    [round3(q.vel[0] - p.vel[0]), round3(q.vel[1] - p.vel[1]), round3(q.vel[2] - p.vel[2])],
                    round3(dist), ye, pe, round3(q.hp / 100.0),
                )
            } else {
                (0.0, 0.0, [0.0, 0.0, 0.0], [0.0, 0.0, 0.0], 100.0, 0.0, 0.0, 1.0)
            };
            let (w_cls, w_rng) = weapon_class_and_range(&p.weapon);
            let spd = round3(p.vel[0].hypot(p.vel[2]));
            let seq = seq_by_ep.entry((p.round, p.pid)).or_insert(0);
            *seq += 1;
            let t_ms = base_epoch_ms + ((tk as f64) * (1000.0 / 64.0)).round() as i64;
            let rec = serde_json::json!({
                "record_type": "tick_peer",
                "schema_version": 2,
                "schema": "c11_krunker_v3",
                "tick": tk,
                "t_ms": t_ms,
                "tick_rate_hz": tick_hz,
                "client_dt_ms": dt_ms,
                "match_id": match_id,
                "round_id": format!("r{:02}", p.round),
                "map_name": map_name,
                "player_id": p.pid,
                "player_sid": p.pid,
                "mode_id": 0,
                "is_human": true,
                "source": source_tag,
                "synthetic": false,
                "pos": p.pos,
                "vel": p.vel,
                "yaw": p.yaw,
                "pitch": p.pitch,
                "input_seq": *seq,
                "input_mask": p.mask,
                "on_ground": p.on_ground,
                "crouch_val": p.crouch,
                "slide_timer": 0.0,
                "can_slide": false,
                "hp": p.hp,
                "max_hp": 100.0,
                "features": {
                    "has_enemy": has_enemy,
                    "enemy_rel_pos": erp,
                    "enemy_rel_vel": erv,
                    "enemy_dist": edist,
                    "enemy_los": enemy_los,
                    "enemy_yaw_err": eyaw,
                    "enemy_pitch_err": epitch,
                    "enemy_hp_ratio": ehp,
                    "rays_8": [1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0],
                    "weapon_class": w_cls,
                    "weapon_range": w_rng,
                    "hp_ratio": round3(p.hp / 100.0),
                    "self_speed": spd
                },
                "cs2_meta": {
                    "steamid": p.sid,
                    "team": p.team,
                    "weapon": p.weapon,
                    "round_num": p.round
                }
            });
            writeln!(fout, "{}", rec).map_err(|e| format!("write jsonl: {e}"))?;
            emitted_rows += 1;
        }
    }
    fout.flush().map_err(|e| format!("flush jsonl: {e}"))?;

    let stats = MatchStats {
        match_id,
        map_name,
        patch_version,
        rounds_count: rounds_seen.len().max(1),
        ticks_emitted: emitted_rows,
        players,
        teams,
    };
    let sjson = serde_json::to_string_pretty(&stats).map_err(|e| format!("ser stats: {e}"))?;
    std::fs::write(&out_stats, format!("{sjson}\n")).map_err(|e| format!("write stats: {e}"))?;
    Ok(())
}

fn main() -> ExitCode {
    match run() {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("cs2-dem-dump error: {e}");
            ExitCode::FAILURE
        }
    }
}
