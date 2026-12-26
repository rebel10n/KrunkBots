use std::env;
use std::path::{Path, PathBuf};
use std::process::Command;

fn compile_c_obj(cc: &str, src: &Path, out_obj: &Path, includes: &[&Path]) {
    let mut cmd = Command::new(cc);
    cmd.args(["-O3", "-std=c11", "-Wall", "-Wextra", "-Werror", "-fPIC", "-c"]);
    for inc in includes {
        cmd.arg(format!("-I{}", inc.display()));
    }
    cmd.arg(src).arg("-o").arg(out_obj);
    let status = cmd.status().expect("failed to spawn C compiler");
    assert!(
        status.success(),
        "C compilation failed for {}",
        src.display()
    );
}

fn main() {
    let manifest_dir = PathBuf::from(env::var("CARGO_MANIFEST_DIR").unwrap());
    let repo_root = manifest_dir
        .parent()
        .and_then(|p| p.parent())
        .expect("crates/kr_rl_env must sit two levels under repo root");
    let c_dir = repo_root.join("c");
    let bot_core_dir = repo_root.join("crates").join("kr_bot_core");
    let bot_core_inc = bot_core_dir.join("include");
    let bot_core_lib_dir = bot_core_dir.join("target").join("release");
    let bot_core_a = bot_core_lib_dir.join("libkr_bot_core.a");

    for f in [
        "kn_rl_env.c",
        "kn_rl_env.h",
        "kn_policy.c",
        "kn_policy.h",
        "kn_map_los.c",
        "kn_map_los.h",
    ] {
        println!("cargo:rerun-if-changed={}", c_dir.join(f).display());
    }
    println!("cargo:rerun-if-changed={}", bot_core_a.display());

    assert!(
        bot_core_a.exists(),
        "missing {}; build crates/kr_bot_core in release mode first",
        bot_core_a.display()
    );

    let out_dir = PathBuf::from(env::var("OUT_DIR").unwrap());
    let cc = env::var("CC").unwrap_or_else(|_| "cc".to_string());
    let includes = [c_dir.as_path(), bot_core_inc.as_path()];

    let objs = [
        ("kn_rl_env.c", out_dir.join("kn_rl_env.o")),
        ("kn_policy.c", out_dir.join("kn_policy.o")),
        ("kn_map_los.c", out_dir.join("kn_map_los.o")),
    ];

    for (src_name, obj_path) in &objs {
        compile_c_obj(&cc, &c_dir.join(src_name), obj_path, &includes);
    }

    let archive = out_dir.join("libkn_rl_env.a");
    let mut ar = Command::new("ar");
    ar.arg("rcs").arg(&archive);
    for (_, obj_path) in &objs {
        ar.arg(obj_path);
    }
    let ar_status = ar.status().expect("failed to spawn ar");
    assert!(ar_status.success(), "ar failed creating {}", archive.display());

    println!("cargo:rustc-link-search=native={}", out_dir.display());
    println!("cargo:rustc-link-lib=static=kn_rl_env");
    println!("cargo:rustc-link-search=native={}", bot_core_lib_dir.display());
    println!("cargo:rustc-link-lib=static=kr_bot_core");
    println!("cargo:rustc-link-lib=m");
    println!("cargo:rustc-link-lib=pthread");
    println!("cargo:rustc-link-lib=dl");
}
