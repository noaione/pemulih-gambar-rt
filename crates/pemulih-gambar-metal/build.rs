use std::env;
use std::path::PathBuf;
use std::process::Command;

const HEADERS: &[&str] = &[
    "shaders/common/math.h",
    "shaders/common/tiling_helpers.h",
    "shaders/gaterv3/common.h",
];

const SOURCES: &[&str] = &[
    "shaders/tiling.metal",
    "shaders/common/conv.metal",
    "shaders/common/conv_sg.metal",
    "shaders/common/conv_sg_f32.metal",
    "shaders/common/conv_winograd.metal",
    "shaders/common/winograd_48.metal",
    "shaders/gaterv3/ops.metal",
    "shaders/gaterv3/norm.metal",
    "shaders/gaterv3/local.metal",
    "shaders/gaterv3/mean.metal",
    "shaders/gaterv3/inception.metal",
    "shaders/gaterv3/attention.metal",
    "shaders/smosr/ops.metal",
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

    // Build Metal 4 MPP TensorOps library separately so base MSL 3.1 stays macOS 14+.
    println!("cargo:rerun-if-changed=shaders/mpp/gemm.metal");
    let mpp_src = manifest_dir.join("shaders/mpp/gemm.metal");
    let mpp_air = out_dir.join("mpp_gemm.air");
    let mpp_lib = out_dir.join("mpp.metallib");
    let compiled = Command::new("xcrun")
        .args([
            "--sdk",
            "macosx",
            "metal",
            "-std=metal4.0",
            "-mmacosx-version-min=26.0",
            "-c",
        ])
        .arg(&mpp_src)
        .arg("-o")
        .arg(&mpp_air)
        .status()
        .is_ok_and(|s| s.success())
        && Command::new("xcrun")
            .args(["--sdk", "macosx", "metal"])
            .arg(&mpp_air)
            .arg("-o")
            .arg(&mpp_lib)
            .status()
            .is_ok_and(|s| s.success());
    if !compiled {
        std::fs::write(&mpp_lib, []).expect("failed to write empty mpp.metallib placeholder");
        println!(
            "cargo:warning=Metal 4 MPP library failed to build; TensorOps path disabled"
        );
    }
}
