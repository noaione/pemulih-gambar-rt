use std::collections::BTreeSet;
use std::env;
use std::ffi::{CStr, CString, OsString};
use std::fs;
use std::hash::{DefaultHasher, Hash, Hasher};
use std::path::{Path, PathBuf};
use std::ptr;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::thread;

use libloading::Library;

// Kernel name -> Fast math
const KERNEL_FAMILIES: [(&str, bool); 11] = [
    ("gaterv3", true),
    ("gaterv2", false),
    ("moesr", false),
    ("gfisrv2", false),
    ("smosr", false),
    ("figsr", false),
    ("mosr", false),
    ("esrgan", false),
    ("dat2", false),
    ("span", false),
    ("fdat", false),
];

const DEFAULT_CUBIN_TARGETS: [&str; 4] = ["sm_75", "sm_86", "sm_89", "sm_120"];
const DEFAULT_PTX_TARGETS: [&str; 2] = ["compute_75", "compute_80"];

#[cfg(windows)]
const NVRTC_REL: &str = "bin\\x86_64\\nvrtc64_130_0.dll";
#[cfg(not(windows))]
const NVRTC_REL: &str = "lib/libnvrtc.so.13";

type NvrtcResult = i32;
type NvrtcProgram = *mut std::ffi::c_void;

struct NvrtcApi {
    _lib: Library,
    #[cfg(windows)]
    _builtins: Vec<Library>,
    #[cfg(not(windows))]
    _builtins: Option<Library>,
    version: unsafe extern "C" fn(*mut i32, *mut i32) -> NvrtcResult,
    create_program: unsafe extern "C" fn(
        *mut NvrtcProgram,
        *const std::ffi::c_char,
        *const std::ffi::c_char,
        i32,
        *const *const std::ffi::c_char,
        *const *const std::ffi::c_char,
    ) -> NvrtcResult,
    destroy_program: unsafe extern "C" fn(*mut NvrtcProgram) -> NvrtcResult,
    compile_program:
        unsafe extern "C" fn(NvrtcProgram, i32, *const *const std::ffi::c_char) -> NvrtcResult,
    get_program_log_size: unsafe extern "C" fn(NvrtcProgram, *mut usize) -> NvrtcResult,
    get_program_log: unsafe extern "C" fn(NvrtcProgram, *mut std::ffi::c_char) -> NvrtcResult,
    get_cubin_size: unsafe extern "C" fn(NvrtcProgram, *mut usize) -> NvrtcResult,
    get_cubin: unsafe extern "C" fn(NvrtcProgram, *mut std::ffi::c_char) -> NvrtcResult,
    get_ptx_size: unsafe extern "C" fn(NvrtcProgram, *mut usize) -> NvrtcResult,
    get_ptx: unsafe extern "C" fn(NvrtcProgram, *mut std::ffi::c_char) -> NvrtcResult,
}

impl NvrtcApi {
    fn load(path: &Path) -> Result<Self, String> {
        // LoadLibraryExW can reject \\?\ paths or forward slashes when resolving sibling DLLs.
        #[cfg(windows)]
        let path = PathBuf::from(
            path.to_string_lossy()
                .trim_start_matches(r"\\?\")
                .replace('/', "\\"),
        );
        let parent = path.parent().ok_or("Invalid NVRTC path")?;
        #[cfg(windows)]
        let _builtins = {
            let existing = env::var_os("PATH").unwrap_or_default();
            let mut paths = vec![parent.to_path_buf()];
            paths.extend(env::split_paths(&existing));
            if let Ok(joined) = env::join_paths(paths) {
                unsafe { env::set_var("PATH", joined) };
            }
            // Preload sibling nvrtc-builtins64_*.dll from the same directory so Windows
            // resolves it regardless of DLL search order rules.
            let mut preloaded = Vec::new();
            if let Ok(entries) = fs::read_dir(parent) {
                for entry in entries.flatten() {
                    let p = entry.path();
                    if p.is_file()
                        && p.file_name()
                            .and_then(|n| n.to_str())
                            .is_some_and(|n| n.starts_with("nvrtc-builtins") && n.ends_with(".dll"))
                        && let Ok(lib) = unsafe { Library::new(&p) }
                    {
                        preloaded.push(lib);
                    }
                }
            }
            preloaded
        };
        #[cfg(not(windows))]
        let _builtins = {
            use libloading::os::unix::Library as UnixLibrary;
            let mut found = None;
            if let Ok(entries) = fs::read_dir(parent) {
                let mut candidates: Vec<PathBuf> = entries
                    .flatten()
                    .map(|e| e.path())
                    .filter(|p| {
                        p.is_file()
                            && p.file_name()
                                .and_then(|n| n.to_str())
                                .is_some_and(|n| n.starts_with("libnvrtc-builtins.so."))
                    })
                    .collect();
                candidates.sort_by_key(|p| p.file_name().map_or(usize::MAX, |n| n.len()));
                if let Some(first) = candidates.into_iter().next() {
                    let lib = unsafe { UnixLibrary::open(Some(&first), libc_rtld_global_now()) }
                        .map_err(|e| format!("Failed to preload {}: {e}", first.display()))?;
                    found = Some(Library::from(lib));
                }
            }
            found
        };

        let lib = unsafe { Library::new(path.as_os_str()) }
            .map_err(|e| format!("Failed to load NVRTC at {}: {e:?}", path.display()))?;

        unsafe {
            let api = Self {
                version: *lib.get(b"nvrtcVersion\0").map_err(|e| e.to_string())?,
                create_program: *lib
                    .get(b"nvrtcCreateProgram\0")
                    .map_err(|e| e.to_string())?,
                destroy_program: *lib
                    .get(b"nvrtcDestroyProgram\0")
                    .map_err(|e| e.to_string())?,
                compile_program: *lib
                    .get(b"nvrtcCompileProgram\0")
                    .map_err(|e| e.to_string())?,
                get_program_log_size: *lib
                    .get(b"nvrtcGetProgramLogSize\0")
                    .map_err(|e| e.to_string())?,
                get_program_log: *lib
                    .get(b"nvrtcGetProgramLog\0")
                    .map_err(|e| e.to_string())?,
                get_cubin_size: *lib.get(b"nvrtcGetCUBINSize\0").map_err(|e| e.to_string())?,
                get_cubin: *lib.get(b"nvrtcGetCUBIN\0").map_err(|e| e.to_string())?,
                get_ptx_size: *lib.get(b"nvrtcGetPTXSize\0").map_err(|e| e.to_string())?,
                get_ptx: *lib.get(b"nvrtcGetPTX\0").map_err(|e| e.to_string())?,
                _builtins,
                _lib: lib,
            };
            let (mut major, mut minor) = (0i32, 0i32);
            let status = (api.version)(&mut major, &mut minor);
            if status != 0 || major != 13 {
                return Err(format!(
                    "Expected CUDA 13 NVRTC at {}, got {major}.{minor} (status {status})",
                    path.display()
                ));
            }
            Ok(api)
        }
    }

    fn compile(
        &self,
        source_dir: &Path,
        includes: &[PathBuf],
        arch: &str,
        fast_math: bool,
    ) -> Result<Vec<u8>, String> {
        let cu_path = source_dir.join("kernels.cu");
        let code =
            fs::read(&cu_path).map_err(|e| format!("Failed to read {}: {e}", cu_path.display()))?;
        let code_c = CString::new(code).map_err(|_| "NUL byte in CUDA source".to_string())?;
        let name_c = CString::new("kernels.cu").unwrap();

        let mut opt_strings = vec![
            CString::new(format!("--gpu-architecture={arch}")).unwrap(),
            CString::new("--std=c++17").unwrap(),
        ];
        for inc in includes
            .iter()
            .chain(std::iter::once(&source_dir.to_path_buf()))
        {
            opt_strings.push(
                CString::new(format!("--include-path={}", inc.display()))
                    .map_err(|_| "Invalid include path".to_string())?,
            );
        }
        if fast_math {
            opt_strings.push(CString::new("--use_fast_math").unwrap());
        }
        let opt_ptrs: Vec<*const std::ffi::c_char> =
            opt_strings.iter().map(|s| s.as_ptr()).collect();
        let opt_count = i32::try_from(opt_ptrs.len())
            .map_err(|_| "Too many NVRTC compiler options".to_string())?;

        let mut prog: NvrtcProgram = ptr::null_mut();
        let create_status = unsafe {
            (self.create_program)(
                &mut prog,
                code_c.as_ptr(),
                name_c.as_ptr(),
                0,
                ptr::null(),
                ptr::null(),
            )
        };
        if create_status != 0 {
            return Err(format!(
                "nvrtcCreateProgram failed with status {create_status}"
            ));
        }

        let result = (|| {
            let status = unsafe { (self.compile_program)(prog, opt_count, opt_ptrs.as_ptr()) };
            let mut log_size = 0usize;
            unsafe { (self.get_program_log_size)(prog, &mut log_size) };
            if log_size > 1 {
                let mut log = vec![0u8; log_size];
                unsafe {
                    (self.get_program_log)(prog, log.as_mut_ptr().cast());
                }
                let text = CStr::from_bytes_until_nul(&log)
                    .map(|s| s.to_string_lossy().into_owned())
                    .unwrap_or_else(|_| String::from_utf8_lossy(&log).into_owned());
                if status != 0 {
                    return Err(format!(
                        "NVRTC failed for {} ({arch}, status {status}):\n{text}",
                        cu_path.display()
                    ));
                }
                for line in text.lines().filter(|l| !l.trim().is_empty()) {
                    println!("cargo:warning=nvrtc({arch}): {line}");
                }
            } else if status != 0 {
                return Err(format!(
                    "NVRTC failed for {} ({arch}, status {status})",
                    cu_path.display()
                ));
            }

            let mut out_size = 0usize;
            if arch.starts_with("sm_") {
                let st = unsafe { (self.get_cubin_size)(prog, &mut out_size) };
                if st != 0 {
                    return Err(format!("nvrtcGetCUBINSize failed: {st}"));
                }
                let mut buf = vec![0u8; out_size];
                let st = unsafe { (self.get_cubin)(prog, buf.as_mut_ptr().cast()) };
                if st != 0 {
                    return Err(format!("nvrtcGetCUBIN failed: {st}"));
                }
                Ok(buf)
            } else {
                let st = unsafe { (self.get_ptx_size)(prog, &mut out_size) };
                if st != 0 {
                    return Err(format!("nvrtcGetPTXSize failed: {st}"));
                }
                let mut buf = vec![0u8; out_size];
                let st = unsafe { (self.get_ptx)(prog, buf.as_mut_ptr().cast()) };
                if st != 0 {
                    return Err(format!("nvrtcGetPTX failed: {st}"));
                }
                Ok(buf)
            }
        })();

        unsafe {
            (self.destroy_program)(&mut prog);
        }
        result
    }
}

#[cfg(not(windows))]
fn libc_rtld_global_now() -> i32 {
    // RTLD_NOW (0x2) | RTLD_GLOBAL (0x100) on glibc/Linux.
    0x102
}

/// Reads a `PGRT_*` build setting, or its older `UMZI_*` name.
fn build_setting(name: &str) -> Option<OsString> {
    env::var_os(format!("PGRT_{name}")).or_else(|| env::var_os(format!("UMZI_{name}")))
}

fn candidate_cuda_roots() -> Vec<PathBuf> {
    let mut roots = Vec::new();
    if let Some(explicit) = build_setting("CUDA_ROOT") {
        roots.push(PathBuf::from(explicit));
    }
    for var in ["CUDA_PATH", "CUDA_HOME", "CUDA_ROOT"] {
        if let Some(val) = env::var_os(var) {
            roots.push(PathBuf::from(val));
        }
    }
    #[cfg(not(windows))]
    {
        for p in ["/usr/local/cuda", "/usr/local/cuda-13"] {
            roots.push(PathBuf::from(p));
        }
    }
    roots
}

fn find_cuda_root(roots: &[PathBuf]) -> Result<PathBuf, String> {
    for root in roots {
        let header = root.join("include/cuda.h");
        if header.is_file() {
            let text = fs::read_to_string(&header)
                .map_err(|e| format!("Failed to read {}: {e}", header.display()))?;
            let version = text.lines().find_map(|line| {
                let rest = line.trim().strip_prefix("#define")?.trim_start();
                let rest = rest.strip_prefix("CUDA_VERSION")?.trim_start();
                rest.split_whitespace().next()?.parse::<u32>().ok()
            });
            if let Some(v) = version {
                if (13020..14000).contains(&v) {
                    return Ok(root.clone());
                }
                if (13000..13020).contains(&v) {
                    println!(
                        "cargo:warning=CUDA headers at {} are version {v}; minimum target is 13.2 (13020)",
                        header.display()
                    );
                    return Ok(root.clone());
                }
            }
        }
    }
    Err("CUDA 13.2+ headers (include/cuda.h) not found. Set PGRT_CUDA_ROOT or CUDA_PATH to a CUDA toolkit or an nvidia/cu13 wheel tree.".into())
}

fn find_nvrtc(cuda_root: &Path, roots: &[PathBuf]) -> Result<PathBuf, String> {
    if let Some(explicit) = build_setting("NVRTC_ROOT") {
        let candidate = PathBuf::from(explicit).join(NVRTC_REL);
        if candidate.is_file() {
            return Ok(candidate);
        }
        return Err(format!(
            "PGRT_NVRTC_ROOT did not contain {}",
            candidate.display()
        ));
    }
    for root in std::iter::once(cuda_root).chain(roots.iter().map(PathBuf::as_path)) {
        let candidate = root.join(NVRTC_REL);
        if candidate.is_file() {
            return Ok(candidate);
        }
    }
    Err(format!(
        "CUDA 13 NVRTC ({NVRTC_REL}) not found. Set PGRT_NVRTC_ROOT to a tree that contains it."
    ))
}

/// Reads an architecture list setting as `(target, capability)` pairs, such as `("sm_86", 86)`.
fn parse_targets(setting: &str, defaults: &[&str], prefix: &str) -> Vec<(String, i32)> {
    let raw = match build_setting(setting).map(OsString::into_string) {
        Some(Ok(val)) if !val.trim().is_empty() => val,
        _ => defaults.join(" "),
    };
    raw.replace(',', " ")
        .split_whitespace()
        .map(|target| {
            let cap = target
                .strip_prefix(prefix)
                .and_then(|s| s.parse::<i32>().ok())
                .unwrap_or_else(|| panic!("Unsupported {setting} target: {target}"));
            (target.to_string(), cap)
        })
        .collect()
}

/// One kernel source compiled for one target.
struct Job<'a> {
    source_dir: &'a Path,
    target: &'a str,
    fast_math: bool,
    file_name: String,
}

struct Builder<'a> {
    nvrtc: &'a NvrtcApi,
    includes: &'a [PathBuf],
    common_dir: PathBuf,
    /// Hash of the compiler and its headers.
    toolchain: u64,
    cache: Option<PathBuf>,
    out: PathBuf,
}

impl Builder<'_> {
    fn run(&self, job: &Job) -> Result<(), String> {
        let dest = self.out.join(&job.file_name);
        let write = |path: &Path, data: &[u8]| {
            fs::write(path, data).map_err(|e| format!("Failed to write {}: {e}", path.display()))
        };
        let cached = match &self.cache {
            Some(dir) => Some(dir.join(format!("{:016x}-{}", self.key(job)?, job.file_name))),
            None => None,
        };
        if let Some(data) = cached.as_ref().and_then(|path| fs::read(path).ok()) {
            return write(&dest, &data);
        }
        let image = self
            .nvrtc
            .compile(job.source_dir, self.includes, job.target, job.fast_math)?;
        let data = miniz_oxide::deflate::compress_to_vec_zlib(&image, 9);
        write(&dest, &data)?;
        if let Some(path) = cached {
            // Rename, so an interrupted build cannot leave a truncated entry.
            let partial = path.with_extension(format!("{}.tmp", std::process::id()));
            write(&partial, &data)?;
            fs::rename(&partial, &path)
                .map_err(|e| format!("Failed to write {}: {e}", path.display()))?;
        }
        Ok(())
    }

    /// Hash of everything that decides the output of `job`.
    fn key(&self, job: &Job) -> Result<u64, String> {
        let mut hasher = DefaultHasher::new();
        // This file holds the compiler and compression options.
        include_str!("build.rs").hash(&mut hasher);
        (self.toolchain, job.target, job.fast_math).hash(&mut hasher);
        for dir in [job.source_dir, &self.common_dir] {
            let mut files: Vec<PathBuf> = fs::read_dir(dir)
                .and_then(|entries| entries.map(|e| e.map(|e| e.path())).collect())
                .map_err(|e| format!("Failed to list {}: {e}", dir.display()))?;
            files.sort();
            for file in files {
                file.file_name().hash(&mut hasher);
                read(&file)?.hash(&mut hasher);
            }
        }
        Ok(hasher.finish())
    }
}

fn read(path: &Path) -> Result<Vec<u8>, String> {
    fs::read(path).map_err(|e| format!("Failed to read {}: {e}", path.display()))
}

/// Compiles every job on as many threads as Cargo allows.
fn run_jobs(builder: &Builder, jobs: &[Job]) {
    let threads = env::var("NUM_JOBS")
        .ok()
        .and_then(|n| n.parse().ok())
        .unwrap_or(1);
    let next = AtomicUsize::new(0);
    thread::scope(|scope| {
        for _ in 0..jobs.len().min(threads) {
            scope.spawn(|| {
                while let Some(job) = jobs.get(next.fetch_add(1, Ordering::Relaxed)) {
                    if let Err(e) = builder.run(job) {
                        // Stop the other threads from starting more work.
                        next.store(jobs.len(), Ordering::Relaxed);
                        panic!("{e}");
                    }
                }
            });
        }
    });
}

fn emit_stub_table(out_file: &Path, ptx_targets: &[(String, i32)]) {
    let mut code = String::from("pub const KERNELS_STUBBED: bool = true;\n");
    let ptx_stubs: String = ptx_targets
        .iter()
        .map(|(_, cap)| format!("KernelImage {{ capability: {cap}, data: &[] }}"))
        .collect::<Vec<_>>()
        .join(", ");
    for (family, _) in KERNEL_FAMILIES {
        let upper = family.to_ascii_uppercase();
        code.push_str(&format!(
            "pub static {upper}_CUBINS: &[KernelImage] = &[];\n\
             pub static {upper}_PTX: &[KernelImage] = &[{ptx_stubs}];\n"
        ));
    }
    code.push_str(&format!(
        "pub static TILING_CUBINS: &[KernelImage] = &[];\n\
         pub static TILING_PTX: &[KernelImage] = &[{ptx_stubs}];\n"
    ));
    fs::write(out_file, code).expect("write stub embedded_kernels.rs");
}

fn main() {
    for name in [
        "CUDA_ROOT",
        "NVRTC_ROOT",
        "CRT_INCLUDE",
        "CCCL_INCLUDE",
        "CUDA_ARCHES",
        "CUDA_PTXES",
        "SKIP_NVRTC",
        "KERNEL_CACHE",
    ] {
        println!("cargo:rerun-if-env-changed=PGRT_{name}");
        println!("cargo:rerun-if-env-changed=UMZI_{name}");
    }
    for var in ["CUDA_PATH", "CUDA_HOME", "CUDA_ROOT"] {
        println!("cargo:rerun-if-env-changed={var}");
    }

    let manifest_dir = PathBuf::from(env::var("CARGO_MANIFEST_DIR").unwrap());
    let native_dir = manifest_dir.join("cuda");
    let out_dir = PathBuf::from(env::var("OUT_DIR").unwrap());
    let embedded_rs = out_dir.join("embedded_kernels.rs");

    for (family, _) in KERNEL_FAMILIES {
        let dir = native_dir.join("kernels").join(family);
        // The whole directory, so headers included by kernels.cu also trigger a rebuild.
        println!("cargo:rerun-if-changed={}", dir.display());
    }
    println!(
        "cargo:rerun-if-changed={}",
        native_dir.join("tiling/kernels.cu").display()
    );
    println!(
        "cargo:rerun-if-changed={}",
        native_dir.join("tiling/grid.h").display()
    );
    println!(
        "cargo:rerun-if-changed={}",
        native_dir.join("common/tensor_core.cuh").display()
    );
    println!(
        "cargo:rerun-if-changed={}",
        native_dir.join("common/resize_rgb.cuh").display()
    );
    println!(
        "cargo:rerun-if-changed={}",
        native_dir.join("common/conv48.cuh").display()
    );

    let ptx_targets = parse_targets("CUDA_PTXES", &DEFAULT_PTX_TARGETS, "compute_");

    if env::var("CARGO_CFG_TARGET_OS").as_deref() == Ok("macos")
        || build_setting("SKIP_NVRTC").is_some_and(|v| v == "1")
    {
        emit_stub_table(&embedded_rs, &ptx_targets);
        return;
    }

    let roots = candidate_cuda_roots();
    let cuda_root = find_cuda_root(&roots).unwrap_or_else(|e| panic!("{e}"));
    let nvrtc_path = find_nvrtc(&cuda_root, &roots).unwrap_or_else(|e| panic!("{e}"));
    let headers = cuda_root.join("include");

    let crt = build_setting("CRT_INCLUDE")
        .map(PathBuf::from)
        .unwrap_or_else(|| headers.clone());
    if !crt.join("crt/mma.h").is_file() {
        panic!(
            "CUDA CRT headers (crt/mma.h) not found under {}",
            crt.display()
        );
    }

    let cccl = build_setting("CCCL_INCLUDE")
        .map(PathBuf::from)
        .or_else(|| {
            [headers.clone(), headers.join("cccl")]
                .into_iter()
                .find(|p| p.join("nv/target").is_file())
        })
        .expect("CUDA CCCL headers (nv/target) not found");

    let nvrtc = NvrtcApi::load(&nvrtc_path).unwrap_or_else(|e| panic!("{e}"));
    let mut toolchain = DefaultHasher::new();
    fs::metadata(&nvrtc_path)
        .expect("stat NVRTC")
        .len()
        .hash(&mut toolchain);
    for header in [headers.join("cuda.h"), crt.join("crt/mma.h")] {
        read(&header)
            .unwrap_or_else(|e| panic!("{e}"))
            .hash(&mut toolchain);
    }

    let mut include_set = BTreeSet::new();
    let mut includes = Vec::new();
    for p in [headers, crt, cccl] {
        if include_set.insert(p.clone()) {
            includes.push(p);
        }
    }

    let arches = if build_setting("CUDA_ARCHES")
        .is_some_and(|v| v.to_string_lossy().trim().eq_ignore_ascii_case("none"))
    {
        Vec::new()
    } else {
        parse_targets("CUDA_ARCHES", &DEFAULT_CUBIN_TARGETS, "sm_")
    };

    let kernel_out = out_dir.join("kernels");
    fs::create_dir_all(&kernel_out).expect("create OUT_DIR/kernels");
    let cache = build_setting("KERNEL_CACHE")
        .filter(|v| !v.is_empty())
        .map(PathBuf::from);
    if let Some(dir) = &cache {
        fs::create_dir_all(dir).expect("create PGRT_KERNEL_CACHE");
    }

    let mut sources: Vec<(&str, PathBuf, bool)> = KERNEL_FAMILIES
        .iter()
        .map(|(name, fast)| (*name, native_dir.join("kernels").join(name), *fast))
        .collect();
    sources.push(("tiling", native_dir.join("tiling"), false));

    let mut generated = String::from("pub const KERNELS_STUBBED: bool = false;\n");
    let mut jobs = Vec::new();
    for (family, source_dir, fast_math) in &sources {
        let upper = family.to_ascii_uppercase();
        for (table, targets, extension) in
            [("CUBINS", &arches, "cubin"), ("PTX", &ptx_targets, "ptx")]
        {
            generated.push_str(&format!(
                "pub static {upper}_{table}: &[KernelImage] = &[\n"
            ));
            for (target, cap) in targets {
                let file_name = format!("{family}-{target}.{extension}.z");
                generated.push_str(&format!(
                    "    KernelImage {{ capability: {cap}, data: include_bytes!(concat!(env!(\"OUT_DIR\"), \"/kernels/{file_name}\")) }},\n"
                ));
                jobs.push(Job {
                    source_dir,
                    target,
                    fast_math: *fast_math,
                    file_name,
                });
            }
            generated.push_str("];\n");
        }
    }

    let builder = Builder {
        nvrtc: &nvrtc,
        includes: &includes,
        common_dir: native_dir.join("common"),
        toolchain: toolchain.finish(),
        cache,
        out: kernel_out,
    };
    // The slowest family, fdat, is near the end; starting with it keeps all threads busy to the end.
    jobs.reverse();
    run_jobs(&builder, &jobs);

    fs::write(&embedded_rs, generated).expect("write embedded_kernels.rs");
}
