use std::env;
use std::path::PathBuf;
use std::process::Command;

fn main() {
    if !cfg!(feature = "rocm") {
        return;
    }

    for name in ["HIPCXX", "PGRT_HIP_ARCH", "ROCM_PATH"] {
        println!("cargo:rerun-if-env-changed={name}");
    }
    println!("cargo:rerun-if-changed=hip");
    println!("cargo:rerun-if-changed=../pemulih-gambar-cuda/cuda/kernels/gaterv3");
    println!("cargo:rerun-if-changed=../pemulih-gambar-cuda/cuda/common/resize_rgb.cuh");
    println!("cargo:rerun-if-changed=../pemulih-gambar-cuda/cuda/tiling");

    let root = env::var_os("ROCM_PATH").map(PathBuf::from);
    let compiler = env::var_os("HIPCXX").map_or_else(
        || {
            root.as_ref()
                .map_or_else(|| "hipcc".into(), |p| p.join("bin/hipcc"))
        },
        PathBuf::from,
    );
    const TARGETS: [&str; 3] = ["gfx11-generic", "gfx1200", "gfx1201"];
    let selected = env::var("PGRT_HIP_ARCH").ok();
    let targets = match selected.as_deref() {
        Some(arch) if TARGETS.contains(&arch) => vec![arch],
        Some(arch) => panic!("Unsupported PGRT_HIP_ARCH {arch:?}; expected one of {TARGETS:?}"),
        None => TARGETS.to_vec(),
    };
    let out = PathBuf::from(env::var_os("OUT_DIR").expect("Cargo OUT_DIR"));
    let status = Command::new(compiler)
        .args([
            "-std=c++17",
            "-O3",
            "--genco",
            "hip/kernels/gaterv3/kernels.hip",
            "-o",
        ])
        .arg(out.join("gaterv3.hsaco"))
        .args(targets.iter().map(|arch| format!("--offload-arch={arch}")))
        .status()
        .expect("run HIP compiler (set HIPCXX or ROCM_PATH)");
    assert!(status.success(), "HIP device compiler failed");
}
