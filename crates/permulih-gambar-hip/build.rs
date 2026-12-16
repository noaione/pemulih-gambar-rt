use std::env;
use std::path::{Path, PathBuf};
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

    let root = env::var_os("ROCM_PATH").map(PathBuf::from);
    let compiler = env::var_os("HIPCXX").map_or_else(
        || {
            root.as_ref()
                .map_or_else(|| "hipcc".into(), |p| p.join("bin/hipcc"))
        },
        PathBuf::from,
    );
    let arch = env::var("PGRT_HIP_ARCH").unwrap_or_else(|_| "gfx1200".into());
    assert!(
        matches!(arch.as_str(), "gfx1200" | "gfx1201"),
        "the prototype targets gfx1200 and gfx1201"
    );
    let out = PathBuf::from(env::var_os("OUT_DIR").expect("Cargo OUT_DIR"));
    let object = out.join("gaterv3.o");
    let status = Command::new(compiler)
        .args(["-std=c++17", "-O3", "-fPIC", "-c", "hip/gaterv3.hip", "-o"])
        .arg(&object)
        .arg(format!("--offload-arch={arch}"))
        .status()
        .expect("run HIP compiler (set HIPCXX or ROCM_PATH)");
    assert!(status.success(), "HIP compiler failed");
    let status = Command::new("ar")
        .arg("crs")
        .arg(out.join("libpgrt_gate_hip.a"))
        .arg(&object)
        .status()
        .expect("archive HIP object");
    assert!(status.success(), "HIP archive failed");

    let lib = root
        .as_deref()
        .unwrap_or(Path::new("/opt/rocm"))
        .join("lib");
    println!("cargo:rustc-link-search=native={}", lib.display());
    println!("cargo:rustc-link-search=native={}", out.display());
    println!("cargo:rustc-link-lib=static=pgrt_gate_hip");
    println!("cargo:rustc-link-lib=dylib=amdhip64");
    println!("cargo:rustc-link-lib=dylib=stdc++");
    println!("cargo:rustc-env=PGRT_COMPILED_HIP_ARCH={arch}");
}
