//! Dump the ground truth KRBOT1 observation features for a set of probe points.
//!
//! The continuous training loop (python/training_loop.py) recomputes the
//! geometry aware part of the 48 dim observation vector from the exported map
//! geometry, because the raw server trajectory records do not carry it. This
//! binary produces the same values from the authoritative Rust code
//! (`kr-server::sim::SpatialWorld` and `kr-bots::features::build_feature_vector`)
//! so the two can be diffed.
//!
//! Input: a JSON array of probes, each
//!   { "map": "burg", "pos": [x, y, z], "vel": [x, y, z], "yaw": 0.0,
//!     "pitch": 0.0, "hp": 100, "enemy_pos": [x, y, z] | null }
//! Output: a JSON array of 48 float observations per probe, plus the raw
//! rays_8 distances.
//!
//! Usage:
//!   dump_feature_probe --in probes.json --out features.json
//!   dump_feature_probe --selftest

use kr_bots::features::{build_feature_vector, BotFeatures, OBS_DIM};
use kr_server::sim::SpatialWorld;
use kr_server::simbots::{has_line_of_sight, probe_horizontal_rays};
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::env;
use std::fs;

const RAY_PROBE_MAX_DIST: f64 = 25.0;

#[derive(Deserialize)]
struct Probe {
    map: String,
    pos: [f64; 3],
    #[serde(default)]
    vel: [f64; 3],
    #[serde(default)]
    yaw: f64,
    #[serde(default)]
    pitch: f64,
    #[serde(default = "default_hp")]
    hp: f64,
    #[serde(default)]
    enemy_pos: Option<[f64; 3]>,
}

fn default_hp() -> f64 {
    100.0
}

#[derive(Serialize)]
struct ProbeOut {
    obs: Vec<f32>,
    rays_8: Vec<f32>,
    ray_distances: Vec<f64>,
    enemy_los: bool,
    has_enemy: bool,
}

fn build_probe(world: &SpatialWorld, probe: &Probe) -> ProbeOut {
    let self_pos = [probe.pos[0] as f32, probe.pos[1] as f32, probe.pos[2] as f32];
    let self_vel = [probe.vel[0] as f32, probe.vel[1] as f32, probe.vel[2] as f32];
    let self_speed = (probe.vel[0] as f64).hypot(probe.vel[2] as f64) as f32;
    let eye = [
        probe.pos[0],
        probe.pos[1] + crate::EYE_HEIGHT,
        probe.pos[2],
    ];

    let rays = probe_horizontal_rays(world, eye, probe.yaw, RAY_PROBE_MAX_DIST);

    // The eight raw distances, reconstructed from the normalized rays that
    // probe_horizontal_rays returns.
    let ray_distances: Vec<f64> = rays.iter().map(|r| (*r as f64) * RAY_PROBE_MAX_DIST).collect();

    let mut features = BotFeatures {
        self_pos,
        self_vel,
        self_speed,
        ..Default::default()
    };
    features.yaw = probe.yaw as f32;
    features.pitch = probe.pitch as f32;
    features.hp_ratio = (probe.hp / 100.0) as f32;

    let mut enemy_los = false;
    if let Some(e_pos) = probe.enemy_pos {
        // Port of kr-server::simbots::lead_aim_angles with the Casual profile
        // (headshot_bias = false), which is the tier the training loop uses.
        //
        //   origin   = player eye
        //   target_y = target.y + adjusted_height * 0.65   (center mass)
        //   yaw      = (-dx).atan2(-dz)
        //   pitch    = dy.atan2(horiz), clamped to [-0.78, 0.78]
        //   dist     = horizontal distance (NOT the 3D distance)
        let origin = eye;
        let target_y = e_pos[1] + TARGET_HEIGHT_FRAC * TARGET_EYE_HEIGHT;
        let dx = e_pos[0] - origin[0];
        let dy = target_y - origin[1];
        let dz = e_pos[2] - origin[2];
        let horiz = (dx * dx + dz * dz).sqrt().max(0.001);
        let aim_yaw = (-dx).atan2(-dz);
        let aim_pitch = dy.atan2(horiz).clamp(-0.78, 0.78);
        let dist = horiz;

        features.has_enemy = true;
        features.enemy_rel_pos = [dx as f32, (e_pos[1] - probe.pos[1]) as f32, dz as f32];
        features.enemy_rel_vel = [0.0, 0.0, 0.0];
        features.enemy_dist = dist as f32;
        features.enemy_yaw_err = wrap_angle_delta(aim_yaw - probe.yaw) as f32;
        features.enemy_pitch_err = (aim_pitch - probe.pitch) as f32;
        features.enemy_hp_ratio = 1.0;
        enemy_los = has_line_of_sight(
            world,
            eye,
            [e_pos[0], e_pos[1] + TARGET_EYE_HEIGHT, e_pos[2]],
        );
        features.enemy_los = enemy_los;
    }
    features.rays_8 = rays;

    let mut obs = vec![0.0f32; OBS_DIM];
    let arr = build_feature_vector(&features);
    obs.copy_from_slice(&arr);

    ProbeOut {
        obs,
        rays_8: rays.to_vec(),
        ray_distances,
        enemy_los,
        has_enemy: probe.enemy_pos.is_some(),
    }
}

const EYE_HEIGHT: f64 = 9.5;
/// `PlayerSim::adjusted_height` for the standard player height (11.0).
const TARGET_EYE_HEIGHT: f64 = 11.0;
/// Casual profile aim height fraction (no headshot bias), from
/// `lead_aim_angles`.
const TARGET_HEIGHT_FRAC: f64 = 0.65;

/// Port of `kr-server::simbots::wrap_angle_delta`: signed wrap into
/// [-PI, PI], no clamping.
fn wrap_angle_delta(mut delta: f64) -> f64 {
    while delta > std::f64::consts::PI {
        delta -= std::f64::consts::TAU;
    }
    while delta < -std::f64::consts::PI {
        delta += std::f64::consts::TAU;
    }
    delta
}

fn main() {
    let args: Vec<String> = env::args().collect();
    let mut in_path = String::new();
    let mut out_path = String::new();
    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "--in" => {
                i += 1;
                in_path = args[i].clone();
            }
            "--out" => {
                i += 1;
                out_path = args[i].clone();
            }
            other => {
                eprintln!("unknown arg: {other}");
                std::process::exit(2);
            }
        }
        i += 1;
    }

    let text = fs::read_to_string(&in_path).expect("read probes json");
    let probes: Vec<Probe> = serde_json::from_str(&text).expect("parse probes json");

    let mut worlds: HashMap<String, SpatialWorld> = HashMap::new();
    let mut results = Vec::with_capacity(probes.len());
    for probe in &probes {
        if !worlds.contains_key(&probe.map) {
            let world = SpatialWorld::load_map(&probe.map)
                .unwrap_or_else(|e| panic!("load map {}: {e}", probe.map));
            worlds.insert(probe.map.clone(), world);
        }
        let world = worlds.get(&probe.map).unwrap();
        results.push(build_probe(world, probe));
    }

    let out = serde_json::to_string(&results).expect("serialize results");
    fs::write(&out_path, out).expect("write results");
    eprintln!("FEATURE_PROBE_OK out={out_path} probes={}", results.len());
}
