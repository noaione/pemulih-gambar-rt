use std::env;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

const DEFAULT_ARCHES: [&str; 3] = ["gfx11-generic", "gfx12-generic", "gfx10-generic"];

/// Model families compiled into HIP code objects. The second entry is the
/// generated Rust static that holds the embedded images.
const FAMILIES: [(&str, &str); 11] = [
    ("gaterv3", "GATERV3_IMAGES"),
    ("span", "SPAN_IMAGES"),
    ("smosr", "SMOSR_IMAGES"),
    ("esrgan", "ESRGAN_IMAGES"),
    ("mosr", "MOSR_IMAGES"),
    ("moesr", "MOESR_IMAGES"),
    ("gaterv2", "GATERV2_IMAGES"),
    ("figsr", "FIGSR_IMAGES"),
    ("fdat", "FDAT_IMAGES"),
    ("dat2", "DAT2_IMAGES"),
    ("gfisrv2", "GFISRV2_IMAGES"),
];

/// Shared tiling and common FP32 kernels compiled once per architecture.
const SHARED_MODULES: [(&str, &str); 2] = [
    ("tiling", "TILING_IMAGES"),
    ("fp32_common", "FP32_COMMON_IMAGES"),
];

#[cfg(windows)]
const HIPCC_REL: &str = "bin/hipcc.exe";
#[cfg(not(windows))]
const HIPCC_REL: &str = "bin/hipcc";

/// Reads a `PGRT_*` build setting, or its older `UMZI_*` name.
fn build_setting(name: &str) -> Option<std::ffi::OsString> {
    env::var_os(format!("PGRT_{name}")).or_else(|| env::var_os(format!("UMZI_{name}")))
}

fn expand_arch(arch: &str, arches: &mut Vec<String>) {
    if arch.eq_ignore_ascii_case("gfx10-generic") {
        for target in ["gfx10-1-generic", "gfx10-3-generic"] {
            if !arches.iter().any(|existing| existing == target) {
                arches.push(target.into());
            }
        }
    } else if !arches.iter().any(|existing| existing == arch) {
        arches.push(arch.into());
    }
}

fn parse_arches() -> Vec<String> {
    let raw = build_setting("HIP_ARCHES").or_else(|| build_setting("HIP_ARCH"));
    match raw {
        Some(value) if value.to_string_lossy().trim().eq_ignore_ascii_case("none") => Vec::new(),
        Some(value) if !value.to_string_lossy().trim().is_empty() => {
            let mut arches = Vec::new();
            for arch in value.to_string_lossy().replace(',', " ").split_whitespace() {
                expand_arch(arch, &mut arches);
            }
            arches
        }
        _ => {
            let mut arches = Vec::new();
            for arch in DEFAULT_ARCHES {
                expand_arch(arch, &mut arches);
            }
            arches
        }
    }
}

fn use_no_matmul_variant(arch: &str) -> bool {
    match build_setting("HIP_VARIANT")
        .and_then(|value| value.into_string().ok())
        .as_deref()
    {
        Some("auto" | "default") | None => arch.starts_with("gfx10"),
        Some("no-matmul" | "scalar") => true,
        Some(other) => panic!("Unsupported PGRT_HIP_VARIANT {other:?}; expected auto or no-matmul"),
    }
}

fn find_compiler() -> PathBuf {
    if let Some(explicit) = env::var_os("HIPCXX") {
        return PathBuf::from(explicit);
    }
    let mut roots = Vec::new();
    if let Some(root) = build_setting("HIP_ROOT") {
        roots.push(PathBuf::from(root));
    }
    for var in ["ROCM_PATH", "HIP_PATH", "ROCM_HOME"] {
        if let Some(value) = env::var_os(var) {
            roots.push(PathBuf::from(value));
        }
    }
    for root in roots {
        let candidate = root.join(HIPCC_REL);
        if candidate.is_file() {
            return candidate;
        }
    }
    PathBuf::from("hipcc")
}

fn safe_file_name(arch: &str) -> String {
    arch.chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || matches!(c, '-' | '_' | '.') {
                c
            } else {
                '_'
            }
        })
        .collect()
}

fn emit_stub(out_file: &Path) {
    let mut stub = String::new();
    for (_, static_name) in FAMILIES.iter().chain(&SHARED_MODULES) {
        stub.push_str(&format!(
            "pub(crate) static {static_name}: &[KernelImage] = &[];\n"
        ));
    }
    fs::write(out_file, stub).expect("write embedded_kernels.rs");
}

fn watch_tree(path: &Path) {
    let Ok(entries) = fs::read_dir(path) else {
        return;
    };
    for entry in entries.flatten() {
        let child = entry.path();
        println!("cargo:rerun-if-changed={}", child.display());
        if child.is_dir() {
            watch_tree(&child);
        }
    }
}

fn compile(compiler: &Path, source: &Path, dest: &Path, arch: &str) -> Result<Vec<String>, String> {
    let output = Command::new(compiler)
        .args(["-std=c++17", "-O3", "--genco", "--offload-compress"])
        .arg(source)
        .arg("-o")
        .arg(dest)
        .arg(format!("--offload-arch={arch}"))
        .output()
        .map_err(|error| {
            format!(
                "Failed to run HIP compiler {} (set HIPCXX, PGRT_HIP_ROOT, or ROCM_PATH): {error}",
                compiler.display()
            )
        })?;
    if !output.status.success() {
        return Err(format!(
            "HIP compiler failed for {arch} with {}:\n{}\n{}",
            output.status,
            String::from_utf8_lossy(&output.stdout),
            String::from_utf8_lossy(&output.stderr)
        ));
    }
    let mut warnings = Vec::new();
    for stream in [&output.stdout, &output.stderr] {
        for line in String::from_utf8_lossy(stream).lines() {
            if !line.trim().is_empty() {
                warnings.push(format!("cargo:warning=hipcc({arch}): {line}"));
            }
        }
    }
    Ok(warnings)
}

fn main() {
    if !cfg!(feature = "rocm") {
        return;
    }

    for var in [
        "HIPCXX",
        "ROCM_PATH",
        "HIP_PATH",
        "ROCM_HOME",
        "HIP_DEVICE_LIB_PATH",
    ] {
        println!("cargo:rerun-if-env-changed={var}");
    }
    for name in [
        "HIP_ARCHES",
        "HIP_ARCH",
        "HIP_ROOT",
        "HIP_VARIANT",
        "SKIP_HIP",
    ] {
        println!("cargo:rerun-if-env-changed=PGRT_{name}");
        println!("cargo:rerun-if-env-changed=UMZI_{name}");
    }
    println!("cargo:rerun-if-changed=hip");
    watch_tree(Path::new("hip"));
    println!("cargo:rerun-if-changed=../pemulih-gambar-cuda/cuda/kernels/gaterv3");
    println!("cargo:rerun-if-changed=../pemulih-gambar-cuda/cuda/common/resize_rgb.cuh");
    println!("cargo:rerun-if-changed=../pemulih-gambar-cuda/cuda/tiling");

    let manifest_dir = PathBuf::from(env::var("CARGO_MANIFEST_DIR").expect("CARGO_MANIFEST_DIR"));
    let out_dir = PathBuf::from(env::var("OUT_DIR").expect("Cargo OUT_DIR"));
    let embedded_rs = out_dir.join("embedded_kernels.rs");
    let arches = parse_arches();
    let skip = build_setting("SKIP_HIP").is_some_and(|value| value == "1");
    if skip || arches.is_empty() {
        emit_stub(&embedded_rs);
        return;
    }

    let compiler = find_compiler();
    let kernel_out = out_dir.join("hip");
    fs::create_dir_all(&kernel_out).expect("create OUT_DIR/hip");

    struct Job {
        family: &'static str,
        static_name: &'static str,
        index: usize,
        arch: String,
        no_matmul: bool,
        source: PathBuf,
        dest: PathBuf,
        file_name: String,
    }
    let mut jobs = Vec::new();
    for (family, static_name) in FAMILIES {
        let source_dir = manifest_dir.join("hip/kernels").join(family);
        let fallback = source_dir.join("kernels_gfx10.hip");
        for (index, arch) in arches.iter().enumerate() {
            let no_matmul = use_no_matmul_variant(arch);
            let source = if no_matmul && fallback.is_file() {
                fallback.clone()
            } else {
                source_dir.join("kernels.hip")
            };
            let file_name = format!("{family}-{index}-{}.hsaco", safe_file_name(arch));
            let dest = kernel_out.join(&file_name);
            jobs.push(Job {
                family,
                static_name,
                index,
                arch: arch.clone(),
                no_matmul,
                source,
                dest,
                file_name,
            });
        }
    }
    for (module, static_name) in SHARED_MODULES {
        let source = if module == "tiling" {
            manifest_dir.join("hip/tiling/kernels.hip")
        } else {
            manifest_dir.join("hip/fp32_common/kernels.hip")
        };
        for (index, arch) in arches.iter().enumerate() {
            let file_name = format!("{module}-{index}-{}.hsaco", safe_file_name(arch));
            let dest = kernel_out.join(&file_name);
            jobs.push(Job {
                family: module,
                static_name,
                index,
                arch: arch.clone(),
                no_matmul: false,
                source: source.clone(),
                dest,
                file_name,
            });
        }
    }
    let workers = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(1)
        .min(jobs.len())
        .max(1);
    let chunk_size = jobs.len().div_ceil(workers);
    let results: Vec<Result<Vec<String>, String>> = std::thread::scope(|scope| {
        let handles: Vec<_> = jobs
            .chunks(chunk_size)
            .map(|chunk| {
                let compiler = &compiler;
                scope.spawn(move || -> Vec<Result<Vec<String>, String>> {
                    chunk
                        .iter()
                        .map(|job| compile(compiler, &job.source, &job.dest, &job.arch))
                        .collect()
                })
            })
            .collect();
        let mut results = Vec::with_capacity(jobs.len());
        for handle in handles {
            let part = handle
                .join()
                .unwrap_or_else(|_| vec![Err("HIP compile worker panicked".into())]);
            results.extend(part);
        }
        results
    });
    for result in results {
        match result {
            Ok(warnings) => {
                for line in warnings {
                    println!("{line}");
                }
            }
            Err(error) => panic!("{error}"),
        }
    }

    let mut generated = String::new();
    for (_, static_name) in FAMILIES.iter().chain(&SHARED_MODULES) {
        generated.push_str(&format!(
            "pub(crate) static {static_name}: &[KernelImage] = &[\n"
        ));
        for job in jobs.iter().filter(|job| job.static_name == *static_name) {
            generated.push_str(&format!(
                "    KernelImage {{ arch: {:?}, no_matmul: {}, data: include_bytes!(concat!(env!(\"OUT_DIR\"), \"/hip/{}\")) }},\n",
                job.arch, job.no_matmul, job.file_name
            ));
            let _ = (job.family, job.index);
        }
        generated.push_str("];\n");
    }
    fs::write(&embedded_rs, generated).expect("write embedded_kernels.rs");
}
