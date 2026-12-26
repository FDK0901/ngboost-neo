//! Builds libngboost from the repository this crate lies in and links it.
//!
//! NGBOOST_LIB_DIR: use the libngboost (shared) in this directory instead.
//! NGBOOST_CMAKE_ARGS: more arguments for CMake, separated by spaces.
use std::path::{Path, PathBuf};
use std::process::Command;
use std::{env, fs};

fn run(command: &mut Command) {
    let status = command
        .status()
        .unwrap_or_else(|e| panic!("cannot run {command:?}: {e} (building libngboost needs CMake 3.24 and a C++17 compiler)"));
    assert!(status.success(), "{command:?} failed");
}

fn link_shared(dir: &Path) {
    println!("cargo:rustc-link-search=native={}", dir.display());
    println!("cargo:rustc-link-lib=dylib=ngboost");
    // for this crate's own tests and examples; dependent programs read
    // DEP_NGBOOST_LIB_DIR or set the library path
    println!("cargo:rustc-link-arg=-Wl,-rpath,{}", dir.display());
    println!("cargo:lib_dir={}", dir.display());
}

fn main() {
    for name in ["NGBOOST_LIB_DIR", "NGBOOST_CMAKE_ARGS"] {
        println!("cargo:rerun-if-env-changed={name}");
    }
    if let Some(dir) = env::var_os("NGBOOST_LIB_DIR") {
        return link_shared(Path::new(&dir));
    }
    let root = PathBuf::from(env::var_os("CARGO_MANIFEST_DIR").unwrap()).join("..");
    let root = fs::canonicalize(&root).unwrap();
    for part in ["CMakeLists.txt", "src", "include", "third_party"] {
        println!("cargo:rerun-if-changed={}", root.join(part).display());
    }
    let build = PathBuf::from(env::var_os("OUT_DIR").unwrap()).join("build");
    let shared = ["CUDA", "ROCM", "MLX"]
        .iter()
        .any(|f| env::var_os(format!("CARGO_FEATURE_{f}")).is_some());

    let mut configure = Command::new("cmake");
    configure.arg("-S").arg(&root).arg("-B").arg(&build);
    configure.args([
        "-DCMAKE_BUILD_TYPE=Release",
        "-DNGB_BUILD_PYTHON=OFF",
        "-DNGB_BUILD_LIB=ON",
    ]);
    for (feature, option) in [
        ("CUDA", "NGB_USE_CUDA"),
        ("ROCM", "NGB_USE_HIP"),
        ("MLX", "NGB_USE_MLX"),
    ] {
        let on = env::var_os(format!("CARGO_FEATURE_{feature}")).is_some();
        configure.arg(format!("-D{option}={}", if on { "ON" } else { "OFF" }));
    }
    if let Ok(more) = env::var("NGBOOST_CMAKE_ARGS") {
        configure.args(more.split_whitespace());
    }
    run(&mut configure);
    let jobs = env::var("NUM_JOBS").unwrap_or_else(|_| "4".into());
    let target = if shared { "ngboost" } else { "ngboost_static" };
    run(Command::new("cmake").arg("--build").arg(&build).args([
        "--target",
        target,
        "--parallel",
        &jobs,
    ]));

    if shared {
        return link_shared(&build);
    }
    println!("cargo:rustc-link-search=native={}", build.display());
    println!("cargo:rustc-link-lib=static=ngboost_static");
    if env::var("CARGO_CFG_TARGET_VENDOR").as_deref() == Ok("apple") {
        println!("cargo:rustc-link-lib=framework=Accelerate");
        println!("cargo:rustc-link-lib=dylib=c++");
    } else {
        println!("cargo:rustc-link-lib=dylib=stdc++");
        println!("cargo:rustc-link-lib=dylib=dl");
        println!("cargo:rustc-link-lib=dylib=pthread");
    }
}
