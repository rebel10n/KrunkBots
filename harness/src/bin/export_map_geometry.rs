use kr_server::sim::{SpatialWorld, PLAYER_EYE_HEIGHT};
use kr_server::simbots::{find_nav_path, has_line_of_sight};
use serde::Serialize;
use std::env;
use std::fs;
use std::path::PathBuf;

const EXPORT_MAPS: &[&str] = &[
    "burg",
    "littletown",
    "sandstorm",
    "subzero",
    "undergrowth",
    "shipment",
    "freight",
];

#[derive(Serialize)]
struct ColliderOut {
    x: f64,
    y: f64,
    z: f64,
    half_x: f64,
    half_y: f64,
    half_z: f64,
    col_half_y: f64,
    is_cylinder: bool,
    rot: [f64; 3],
}

#[derive(Serialize)]
struct RampOut {
    min: [f64; 3],
    max: [f64; 3],
    high_dir: [f64; 3],
    rot: [f64; 3],
}

#[derive(Serialize)]
struct SpawnOut {
    pos: [f64; 3],
    team: u8,
    comp: bool,
    team_only: bool,
    yaw: f64,
}

#[derive(Serialize)]
struct ObjectiveOut {
    id: u32,
    pos: [f64; 3],
    radius: f64,
}

#[derive(Serialize)]
struct NavSampleOut {
    from_spawn: usize,
    to_spawn: usize,
    waypoints: Vec<[f64; 3]>,
}

#[derive(Serialize)]
struct MapStatsOut {
    collider_count: usize,
    rotated_collider_count: usize,
    cylinder_collider_count: usize,
    ramp_count: usize,
    spawn_count: usize,
    objective_count: usize,
    bounds_min: [f64; 3],
    bounds_max: [f64; 3],
    spawn_pair_count: usize,
    spawn_pair_los_open: usize,
    spawn_pair_los_blocked: usize,
    nav_sample_count: usize,
    nav_sample_nonempty: usize,
}

#[derive(Serialize)]
struct MapGeometryOut {
    schema_version: u32,
    source: &'static str,
    slug: String,
    map_index: u32,
    map_name: String,
    death_y: f64,
    player_eye_height: f64,
    colliders: Vec<ColliderOut>,
    ramps: Vec<RampOut>,
    spawns: Vec<SpawnOut>,
    objectives: Vec<ObjectiveOut>,
    spawn_los_matrix: Vec<Vec<bool>>,
    nav_samples: Vec<NavSampleOut>,
    stats: MapStatsOut,
}

#[derive(Serialize)]
struct IndexEntry {
    slug: String,
    map_index: u32,
    map_name: String,
    file: String,
    stats: MapStatsOut,
}

#[derive(Serialize)]
struct IndexOut {
    schema_version: u32,
    source: &'static str,
    maps: Vec<IndexEntry>,
}

fn export_one(slug: &str, out_dir: &PathBuf) -> Result<IndexEntry, String> {
    let world = SpatialWorld::load_map(slug)
        .map_err(|e| format!("failed to load map '{slug}': {e}"))?;

    let mut bmin = [f64::INFINITY; 3];
    let mut bmax = [f64::NEG_INFINITY; 3];
    let mut rotated_count = 0usize;
    let mut cyl_count = 0usize;

    let colliders: Vec<ColliderOut> = world
        .colliders
        .iter()
        .map(|c| {
            let ext = c.world_aabb_half_extents();
            let mn = [c.x - ext[0], c.y - ext[1], c.z - ext[2]];
            let mx = [c.x + ext[0], c.y + ext[1], c.z + ext[2]];
            for i in 0..3 {
                if mn[i] < bmin[i] {
                    bmin[i] = mn[i];
                }
                if mx[i] > bmax[i] {
                    bmax[i] = mx[i];
                }
            }
            if c.has_rotation() {
                rotated_count += 1;
            }
            if c.is_cylinder {
                cyl_count += 1;
            }
            ColliderOut {
                x: c.x,
                y: c.y,
                z: c.z,
                half_x: c.half_x,
                half_y: c.half_y,
                half_z: c.half_z,
                col_half_y: c.col_half_y,
                is_cylinder: c.is_cylinder,
                rot: c.rot,
            }
        })
        .collect();

    if !bmin[0].is_finite() {
        bmin = [0.0; 3];
        bmax = [0.0; 3];
    }

    let ramps: Vec<RampOut> = world
        .ramps
        .iter()
        .map(|r| RampOut {
            min: [r.min.x as f64, r.min.y as f64, r.min.z as f64],
            max: [r.max.x as f64, r.max.y as f64, r.max.z as f64],
            high_dir: [r.high_dir.x as f64, r.high_dir.y as f64, r.high_dir.z as f64],
            rot: [r.rot[0] as f64, r.rot[1] as f64, r.rot[2] as f64],
        })
        .collect();

    let spawns: Vec<SpawnOut> = world
        .spawns
        .iter()
        .enumerate()
        .map(|(i, pos)| {
            let meta = world.spawn_meta.get(i);
            SpawnOut {
                pos: *pos,
                team: meta.map(|m| m.team).unwrap_or(0),
                comp: meta.map(|m| m.comp).unwrap_or(false),
                team_only: meta.map(|m| m.team_only).unwrap_or(false),
                yaw: meta.map(|m| m.yaw).unwrap_or(0.0),
            }
        })
        .collect();

    let objectives: Vec<ObjectiveOut> = world
        .objectives
        .iter()
        .map(|o| ObjectiveOut {
            id: o.id,
            pos: [o.x, o.y, o.z],
            radius: o.radius,
        })
        .collect();

    let n = spawns.len();
    let mut spawn_los_matrix = vec![vec![false; n]; n];
    let mut pair_count = 0usize;
    let mut los_open = 0usize;
    let mut los_blocked = 0usize;

    for i in 0..n {
        let eye_i = [
            spawns[i].pos[0],
            spawns[i].pos[1] + PLAYER_EYE_HEIGHT,
            spawns[i].pos[2],
        ];
        spawn_los_matrix[i][i] = true;
        for j in (i + 1)..n {
            let eye_j = [
                spawns[j].pos[0],
                spawns[j].pos[1] + PLAYER_EYE_HEIGHT,
                spawns[j].pos[2],
            ];
            let los = has_line_of_sight(&world, eye_i, eye_j);
            spawn_los_matrix[i][j] = los;
            spawn_los_matrix[j][i] = los;
            pair_count += 1;
            if los {
                los_open += 1;
            } else {
                los_blocked += 1;
            }
        }
    }

    // Export real A* + string-pulled nav paths from Rust for a deterministic subset of spawn pairs.
    let mut nav_samples = Vec::new();
    let mut nav_nonempty = 0usize;
    let stride = if n > 12 { (n / 6).max(1) } else { 1 };
    let anchors: Vec<usize> = (0..n).step_by(stride).take(6).collect();
    for &i in &anchors {
        for &j in &anchors {
            if i >= j {
                continue;
            }
            let path = find_nav_path(&world, spawns[i].pos, spawns[j].pos);
            if !path.is_empty() {
                nav_nonempty += 1;
            }
            nav_samples.push(NavSampleOut {
                from_spawn: i,
                to_spawn: j,
                waypoints: path,
            });
        }
    }

    let stats = MapStatsOut {
        collider_count: colliders.len(),
        rotated_collider_count: rotated_count,
        cylinder_collider_count: cyl_count,
        ramp_count: ramps.len(),
        spawn_count: spawns.len(),
        objective_count: objectives.len(),
        bounds_min: bmin,
        bounds_max: bmax,
        spawn_pair_count: pair_count,
        spawn_pair_los_open: los_open,
        spawn_pair_los_blocked: los_blocked,
        nav_sample_count: nav_samples.len(),
        nav_sample_nonempty: nav_nonempty,
    };

    let filename = format!("{slug}.json");
    let out = MapGeometryOut {
        schema_version: 1,
        source: "kr-server::sim::SpatialWorld::load_map",
        slug: slug.to_string(),
        map_index: world.map_index,
        map_name: world.map_name,
        death_y: world.death_y,
        player_eye_height: PLAYER_EYE_HEIGHT,
        colliders,
        ramps,
        spawns,
        objectives,
        spawn_los_matrix,
        nav_samples,
        stats: MapStatsOut { ..stats },
    };

    let path = out_dir.join(&filename);
    let json = serde_json::to_string(&out).map_err(|e| format!("serialize {slug}: {e}"))?;
    fs::write(&path, json).map_err(|e| format!("write {}: {e}", path.display()))?;

    println!(
        "exported {slug} (idx={}): {} colliders ({} rot, {} cyl), {} ramps, {} spawns, {} obj, los_open={}/{} ({:.1}%), nav_ok={}/{}",
        out.map_index,
        out.stats.collider_count,
        out.stats.rotated_collider_count,
        out.stats.cylinder_collider_count,
        out.stats.ramp_count,
        out.stats.spawn_count,
        out.stats.objective_count,
        out.stats.spawn_pair_los_open,
        out.stats.spawn_pair_count,
        if out.stats.spawn_pair_count > 0 {
            100.0 * out.stats.spawn_pair_los_open as f64 / out.stats.spawn_pair_count as f64
        } else {
            0.0
        },
        out.stats.nav_sample_nonempty,
        out.stats.nav_sample_count,
    );

    Ok(IndexEntry {
        slug: slug.to_string(),
        map_index: out.map_index,
        map_name: out.map_name,
        file: filename,
        stats: out.stats,
    })
}

fn main() {
    let args: Vec<String> = env::args().collect();
    let out_dir = args
        .get(1)
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from("/var/tmp/krunk-data/map_geometry"));
    fs::create_dir_all(&out_dir).expect("create output directory");

    let mut entries = Vec::new();
    for slug in EXPORT_MAPS {
        match export_one(slug, &out_dir) {
            Ok(e) => entries.push(e),
            Err(err) => {
                eprintln!("ERROR: {err}");
                std::process::exit(1);
            }
        }
    }

    let index = IndexOut {
        schema_version: 1,
        source: "kr-server::sim::SpatialWorld::load_map",
        maps: entries,
    };
    let index_path = out_dir.join("index.json");
    let json = serde_json::to_string_pretty(&index).expect("serialize index");
    fs::write(&index_path, json).expect("write index.json");
    println!("wrote {}", index_path.display());
}
