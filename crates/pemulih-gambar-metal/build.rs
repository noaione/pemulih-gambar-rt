use std::env;
use std::path::PathBuf;
use std::process::Command;

const HEADERS: &[&str] = &["shaders/common/math.h", "shaders/gaterv3/common.h"];

const SOURCES: &[&str] = &[
    "shaders/tiling.metal",
    "shaders/common/conv.metal",
    "shaders/common/conv_sg.metal",
    "shaders/common/conv_winograd.metal",
    "shaders/gaterv3/ops.metal",
    "shaders/gaterv3/norm.metal",
    "shaders/gaterv3/local.metal",
    "shaders/gaterv3/mean.metal",
    "shaders/gaterv3/inception.metal",
    "shaders/gaterv3/attention.metal",
];

fn main() {
    for path in HEADERS.iter().chain(SOURCES.iter()) {
        println!("cargo:rerun-if-changed={path}");
    }

    if env::var("CARGO_CFG_TARGET_OS").as_deref() != Ok("macos") {
        return;
    }

    let out_dir = PathBuf::from(env::var_os("OUT_DIR").expect("OUT_DIR not set"));
    let manifest_dir = PathBuf::from(env::var_os("CARGO_MANIFEST_DIR").expect("CARGO_MANIFEST_DIR"));
    let shaders_dir = manifest_dir.join("shaders");

    let mut airs = Vec::with_capacity(SOURCES.len());
    for rel in SOURCES {
        let src = manifest_dir.join(rel);
        let air_name = rel
            .trim_start_matches("shaders/")
            .trim_end_matches(".metal")
            .replace('/', "_");
        let air = out_dir.join(format!("{air_name}.air"));
        let status = Command::new("xcrun")
            .args([
                "--sdk",
                "macosx",
                "metal",
                "-std=metal3.1",
                "-mmacosx-version-min=14.0",
                "-fmetal-math-mode=safe",
                "-I",
            ])
            .arg(&shaders_dir)
            .arg("-c")
            .arg(&src)
            .arg("-o")
            .arg(&air)
            .status()
            .expect("failed to invoke xcrun metal");
        if !status.success() {
            panic!("failed to compile {rel} (status: {status})");
        }
        airs.push(air);
    }

    let metallib = out_dir.join("shaders.metallib");
    let status = Command::new("xcrun")
        .args(["--sdk", "macosx", "metal"])
        .args(&airs)
        .arg("-o")
        .arg(&metallib)
        .status()
        .expect("failed to invoke xcrun metal linker");
    if !status.success() {
        panic!("failed to link shaders.metallib (status: {status})");
    }
}
