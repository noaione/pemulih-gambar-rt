//! Compiles the GLSL compute shaders to SPIR-V with the Vulkan SDK's `glslc`,
//! validates each module with `spirv-val`, and writes `shaders.rs` for `include_bytes!`.

use std::env;
use std::fmt::Write as _;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

const V12: &str = "vulkan1.2";
const V13: &str = "vulkan1.3";

/// (embedded name, source under shaders/, target env, defines)
const VARIANTS: &[(&str, &str, &str, &[&str])] = &[
    (
        "GATERV3_INCEPTION_TILED",
        "gaterv3/inception_tiled",
        V12,
        &["HALF_STORAGE"],
    ),
    ("SMOSR_BASELINE", "smosr/baseline", V12, &[]),
    ("COMMON_CONV", "common/conv", V12, &[]),
    ("COMMON_CONV_FP32", "common/conv_fp32", V12, &[]),
    ("COMMON_CONV_FP32_HALO", "common/conv_fp32_halo", V12, &[]),
    (
        "COMMON_CONV_HALF",
        "common/conv",
        V12,
        &["HALF_STORAGE", "FLOAT_BIAS"],
    ),
    (
        "COMMON_CONV_HALF_BIAS",
        "common/conv",
        V12,
        &["HALF_STORAGE"],
    ),
    (
        "COMMON_CONV_GEMM",
        "common/conv_gemm",
        V12,
        &["HALF_STORAGE", "HALF_MATH"],
    ),
    (
        "COMMON_CONV_GEMM_MIXED",
        "common/conv_gemm",
        V12,
        &["HALF_STORAGE", "FLOAT_BIAS"],
    ),
    (
        "COMMON_CONV_GEMM_FULL_HALF",
        "common/conv_gemm",
        V12,
        &["HALF_STORAGE", "HALF_MATH", "FULL_HALF_ACCUMULATION"],
    ),
    (
        "COMMON_CONV_COOPMAT",
        "common/conv_coopmat",
        V13,
        &["HALF_STORAGE", "HALF_MATH"],
    ),
    (
        "COMMON_CONV_COOPMAT_FULL_HALF",
        "common/conv_coopmat",
        V13,
        &["HALF_STORAGE", "HALF_MATH", "FULL_HALF_ACCUMULATION"],
    ),
    (
        "COMMON_CONV_COOPMAT_HALO",
        "common/conv_coopmat_halo",
        V13,
        &["HALF_STORAGE", "HALF_MATH"],
    ),
    (
        "COMMON_CONV_COOPMAT_HALO_FULL_HALF",
        "common/conv_coopmat_halo",
        V13,
        &["HALF_STORAGE", "HALF_MATH", "FULL_HALF_ACCUMULATION"],
    ),
    (
        "COMMON_CONV_COOPMAT_HALO16",
        "common/conv_coopmat_halo",
        V13,
        &["HALF_STORAGE", "HALF_MATH", "HALO_16X16"],
    ),
    (
        "COMMON_CONV_COOPMAT_HALO16_FULL_HALF",
        "common/conv_coopmat_halo",
        V13,
        &[
            "HALF_STORAGE",
            "HALF_MATH",
            "HALO_16X16",
            "FULL_HALF_ACCUMULATION",
        ],
    ),
    (
        "COMMON_CONV_COOPMAT_OUT_FP32",
        "common/conv_coopmat",
        V13,
        &["HALF_STORAGE", "HALF_MATH", "OUT_FP32", "FLOAT_BIAS"],
    ),
    (
        "COMMON_CONV_GEMM_OUT_FP32",
        "common/conv_gemm",
        V12,
        &["HALF_STORAGE", "FLOAT_BIAS", "OUT_FP32"],
    ),
    (
        "COMMON_CONV_GEMM_HALF_OUT_FP32",
        "common/conv_gemm",
        V12,
        &["HALF_STORAGE", "HALF_MATH", "FLOAT_BIAS", "OUT_FP32"],
    ),
    ("SMOSR_OPS", "smosr/ops", V12, &[]),
    ("SMOSR_OPS_HALF", "smosr/ops", V12, &["HALF_STORAGE"]),
    ("GATERV2_OPS", "gaterv2/ops", V12, &[]),
    ("GATERV2_OPS_HALF", "gaterv2/ops", V12, &["HALF_STORAGE"]),
    ("GATERV2_NORM", "gaterv2/norm", V12, &[]),
    ("GATERV2_NORM_HALF", "gaterv2/norm", V12, &["HALF_STORAGE"]),
    ("GATERV2_LOCAL_GATE", "gaterv2/local_gate", V12, &[]),
    (
        "GATERV2_LOCAL_GATE_HALF",
        "gaterv2/local_gate",
        V12,
        &["HALF_STORAGE"],
    ),
    ("GATERV2_POOL_PROJECT", "gaterv2/pool_project", V12, &[]),
    (
        "GATERV2_POOL_PROJECT_HALF",
        "gaterv2/pool_project",
        V12,
        &["HALF_STORAGE"],
    ),
    ("GATERV2_INCEPTION", "gaterv2/inception", V12, &[]),
    (
        "GATERV2_INCEPTION_HALF",
        "gaterv2/inception",
        V12,
        &["HALF_STORAGE"],
    ),
    ("GATERV2_ATTN_PREPARE", "gaterv2/attn_prepare", V12, &[]),
    (
        "GATERV2_ATTN_PREPARE_HALF",
        "gaterv2/attn_prepare",
        V12,
        &["HALF_STORAGE"],
    ),
    ("GATERV2_ATTN_REDUCE", "gaterv2/attn_reduce", V12, &[]),
    (
        "GATERV2_ATTN_REDUCE_HALF",
        "gaterv2/attn_reduce",
        V12,
        &["HALF_STORAGE"],
    ),
    ("GATERV2_ATTN_GATE", "gaterv2/attn_gate", V12, &[]),
    (
        "GATERV2_ATTN_GATE_HALF",
        "gaterv2/attn_gate",
        V12,
        &["HALF_STORAGE"],
    ),
    ("FIGSR_OPS", "figsr/ops", V12, &[]),
    ("FIGSR_OPS_HALF", "figsr/ops", V12, &["HALF_STORAGE"]),
    ("FIGSR_NORM", "figsr/norm", V12, &[]),
    ("FIGSR_NORM_HALF", "figsr/norm", V12, &["HALF_STORAGE"]),
    ("FIGSR_FFT_ROWS", "figsr/fft_rows", V12, &[]),
    (
        "FIGSR_FFT_ROWS_HALF",
        "figsr/fft_rows",
        V12,
        &["HALF_STORAGE"],
    ),
    ("FIGSR_FFT_COLS", "figsr/fft_cols", V12, &[]),
    (
        "FIGSR_FFT_COLS_HALF",
        "figsr/fft_cols",
        V12,
        &["HALF_STORAGE"],
    ),
    ("FIGSR_SPATIAL_CONV", "figsr/spatial_conv", V12, &[]),
    (
        "FIGSR_SPATIAL_CONV_HALF",
        "figsr/spatial_conv",
        V12,
        &["HALF_STORAGE"],
    ),
    (
        "FIGSR_SPATIAL_CONV_HALF_MATH",
        "figsr/spatial_conv",
        V12,
        &["HALF_STORAGE", "HALF_MATH"],
    ),
    ("FIGSR_FFT_STOCKHAM", "figsr/fft_stockham", V12, &[]),
    (
        "FIGSR_FFT_STOCKHAM_HALF",
        "figsr/fft_stockham",
        V12,
        &["HALF_STORAGE"],
    ),
    ("FIGSR_SPECTRAL_NORM", "figsr/spectral_norm", V12, &[]),
    (
        "FIGSR_SPECTRAL_NORM_HALF",
        "figsr/spectral_norm",
        V12,
        &["HALF_STORAGE"],
    ),
    ("FIGSR_SPECTRAL_FPE", "figsr/spectral_fpe", V12, &[]),
    (
        "FIGSR_SPECTRAL_FPE_HALF",
        "figsr/spectral_fpe",
        V12,
        &["HALF_STORAGE"],
    ),
    ("MOESR_OPS", "moesr/ops", V12, &[]),
    ("MOESR_OPS_HALF", "moesr/ops", V12, &["HALF_STORAGE"]),
    ("MOESR_NORM", "moesr/norm", V12, &[]),
    ("MOESR_NORM_HALF", "moesr/norm", V12, &["HALF_STORAGE"]),
    ("MOESR_GATE_FUSED", "moesr/gate_fused", V12, &[]),
    (
        "MOESR_GATE_FUSED_HALF",
        "moesr/gate_fused",
        V12,
        &["HALF_STORAGE"],
    ),
    ("MOESR_GATE_MISH", "moesr/gate_mish", V12, &[]),
    (
        "MOESR_GATE_MISH_HALF",
        "moesr/gate_mish",
        V12,
        &["HALF_STORAGE"],
    ),
    ("MOSR_OPS", "mosr/ops", V12, &[]),
    ("MOSR_OPS_HALF", "mosr/ops", V12, &["HALF_STORAGE"]),
    ("MOSR_NORM", "mosr/norm", V12, &[]),
    ("MOSR_NORM_HALF", "mosr/norm", V12, &["HALF_STORAGE"]),
    ("MOSR_GATE_SPLIT", "mosr/gate_split", V12, &[]),
    (
        "MOSR_GATE_SPLIT_HALF",
        "mosr/gate_split",
        V12,
        &["HALF_STORAGE"],
    ),
    ("MOSR_DW_CONV", "mosr/dw_conv", V12, &[]),
    ("MOSR_DW_CONV_HALF", "mosr/dw_conv", V12, &["HALF_STORAGE"]),
    (
        "MOSR_DW_CONV_K7_HALF",
        "mosr/dw_conv",
        V12,
        &["HALF_STORAGE", "FIXED_K=7"],
    ),
    (
        "MOSR_DW_CONV_K17_HALF",
        "mosr/dw_conv",
        V12,
        &["HALF_STORAGE", "FIXED_K=17"],
    ),
    ("MOESR_BASELINE", "moesr/baseline", V12, &[]),
    ("MOSR_BASELINE", "mosr/baseline", V12, &[]),
    ("FIGSR_BASELINE", "figsr/baseline", V12, &[]),
    ("GFISRV2_BASELINE", "gfisrv2/baseline", V12, &[]),
    ("GATERV2_BASELINE", "gaterv2/baseline", V12, &[]),
    ("TILING", "tiling", V12, &[]),
    (
        "GATERV3_CONV_COOPMAT",
        "gaterv3/conv_coopmat",
        V13,
        &["HALF_STORAGE", "HALF_MATH"],
    ),
    (
        "GATERV3_CONV_COOPMAT_HALO_FULL_HALF",
        "gaterv3/conv_coopmat_halo",
        V13,
        &["HALF_STORAGE", "HALF_MATH", "FULL_HALF_ACCUMULATION"],
    ),
    (
        "GATERV3_CONV_COOPMAT_FULL_HALF",
        "gaterv3/conv_coopmat",
        V13,
        &["HALF_STORAGE", "HALF_MATH", "FULL_HALF_ACCUMULATION"],
    ),
    (
        "GATERV3_INCEPTION_QUARTET",
        "gaterv3/inception_quartet",
        V12,
        &["HALF_STORAGE"],
    ),
    (
        "GATERV3_LOCAL_QUARTET",
        "gaterv3/local_quartet",
        V12,
        &["HALF_STORAGE"],
    ),
    (
        "GATERV3_NORM_QUARTET",
        "gaterv3/norm_quartet",
        V12,
        &["HALF_STORAGE"],
    ),
    (
        "GATERV3_POINTWISE",
        "gaterv3/pointwise",
        V12,
        &["HALF_STORAGE"],
    ),
    ("GATERV3_INCEPTION", "gaterv3/inception", V12, &[]),
    (
        "GATERV3_INCEPTION_HALF",
        "gaterv3/inception",
        V12,
        &["HALF_STORAGE"],
    ),
    ("GATERV3_CONV", "gaterv3/conv", V12, &[]),
    ("GATERV3_ELEMENT", "gaterv3/element", V12, &[]),
    ("GATERV3_REDUCE", "gaterv3/reduce", V12, &[]),
    ("GATERV3_ATTENTION", "gaterv3/attention", V12, &[]),
    ("GATERV3_CONV_FAST", "gaterv3/conv_fast", V12, &[]),
    ("GATERV3_MEAN_FAST", "gaterv3/mean_fast", V12, &[]),
    ("GATERV3_NORM_FAST", "gaterv3/norm_fast", V12, &[]),
    ("GATERV3_GATES", "gaterv3/gates", V12, &[]),
    ("GATERV3_CONV_HALF", "gaterv3/conv", V12, &["HALF_STORAGE"]),
    (
        "GATERV3_ELEMENT_HALF",
        "gaterv3/element",
        V12,
        &["HALF_STORAGE"],
    ),
    (
        "GATERV3_REDUCE_HALF",
        "gaterv3/reduce",
        V12,
        &["HALF_STORAGE"],
    ),
    (
        "GATERV3_ATTENTION_HALF",
        "gaterv3/attention",
        V12,
        &["HALF_STORAGE"],
    ),
    (
        "GATERV3_CONV_FAST_HALF",
        "gaterv3/conv_fast",
        V12,
        &["HALF_STORAGE"],
    ),
    (
        "GATERV3_MEAN_FAST_HALF",
        "gaterv3/mean_fast",
        V12,
        &["HALF_STORAGE"],
    ),
    (
        "GATERV3_NORM_FAST_HALF",
        "gaterv3/norm_fast",
        V12,
        &["HALF_STORAGE"],
    ),
    (
        "GATERV3_GATES_HALF",
        "gaterv3/gates",
        V12,
        &["HALF_STORAGE"],
    ),
    (
        "GATERV3_CONV_NATIVE_HALF",
        "gaterv3/conv_fast",
        V12,
        &["HALF_STORAGE", "HALF_MATH"],
    ),
    (
        "GATERV3_CONV_NATIVE_HALF_FP32_STORAGE",
        "gaterv3/conv_fast",
        V12,
        &["HALF_MATH"],
    ),
    (
        "GATERV3_CONV_HALF2",
        "gaterv3/conv_fast",
        V12,
        &["HALF_STORAGE", "HALF_MATH", "HALF2_LOADS"],
    ),
    (
        "GATERV3_PROJECTION",
        "gaterv3/projection",
        V12,
        &["HALF_STORAGE"],
    ),
    (
        "GATERV3_PROJECTION_MATRIX",
        "gaterv3/projection_matrix",
        V13,
        &["HALF_STORAGE"],
    ),
    (
        "GATERV3_CONV_MATRIX",
        "gaterv3/conv_matrix",
        V13,
        &["HALF_STORAGE"],
    ),
    (
        "GATERV3_CONV_WINOGRAD",
        "gaterv3/conv_winograd",
        V12,
        &["HALF_STORAGE"],
    ),
    (
        "GATERV3_CONV_GEMM",
        "gaterv3/conv_gemm",
        V12,
        &["HALF_STORAGE", "HALF_MATH"],
    ),
    (
        "GATERV3_CONV_GEMM_FULL_HALF",
        "gaterv3/conv_gemm",
        V12,
        &["HALF_STORAGE", "HALF_MATH", "FULL_HALF_ACCUMULATION"],
    ),
    (
        "GATERV3_CONV_WINOGRAD_REUSE",
        "gaterv3/conv_winograd_reuse",
        V12,
        &["HALF_STORAGE"],
    ),
    (
        "GATERV3_CONV_WINOGRAD_REUSE_FULL_HALF",
        "gaterv3/conv_winograd_reuse",
        V12,
        &["HALF_STORAGE", "FULL_HALF_ACCUMULATION"],
    ),
    (
        "GATERV3_CONV_WINOGRAD_REUSE_SPAN",
        "gaterv3/conv_winograd_reuse",
        V12,
        &["HALF_STORAGE", "FUSE_SPAN"],
    ),
    (
        "GATERV3_CONV_WINOGRAD_REUSE_SPAN_FULL_HALF",
        "gaterv3/conv_winograd_reuse",
        V12,
        &["HALF_STORAGE", "FUSE_SPAN", "FULL_HALF_ACCUMULATION"],
    ),
];

fn sdk_tool(name: &str) -> PathBuf {
    let exe = format!("{name}{}", env::consts::EXE_SUFFIX);
    if let Some(sdk) = env::var_os("VULKAN_SDK") {
        for bin in ["Bin", "bin"] {
            let path = Path::new(&sdk).join(bin).join(&exe);
            if path.is_file() {
                return path;
            }
        }
    }
    PathBuf::from(exe)
}

fn run(command: &mut Command, what: &str) {
    let output = command.output().unwrap_or_else(|e| {
        panic!(
            "{what}: cannot run {:?} ({e}); install the Vulkan SDK and set VULKAN_SDK",
            command.get_program()
        )
    });
    if !output.status.success() {
        panic!(
            "{what} failed:\n{}{}",
            String::from_utf8_lossy(&output.stdout),
            String::from_utf8_lossy(&output.stderr)
        );
    }
}

fn main() {
    let root = PathBuf::from(env::var("CARGO_MANIFEST_DIR").unwrap()).join("shaders");
    let out = PathBuf::from(env::var("OUT_DIR").unwrap());
    let glslc = sdk_tool("glslc");
    let spirv_val = sdk_tool("spirv-val");
    println!("cargo:rerun-if-env-changed=VULKAN_SDK");
    println!("cargo:rerun-if-changed=shaders");

    let mut index = String::new();
    for &(name, source, target, defines) in VARIANTS {
        let input = root.join(format!("{source}.comp"));
        let spv = out.join(format!("{}.spv", name.to_ascii_lowercase()));
        let mut compile = Command::new(&glslc);
        compile
            .arg(format!("--target-env={target}"))
            .arg("-O")
            .arg("-I")
            .arg(&root)
            .args(defines.iter().map(|d| format!("-D{d}")))
            .arg(&input)
            .arg("-o")
            .arg(&spv);
        run(&mut compile, &format!("glslc {name}"));
        run(
            Command::new(&spirv_val)
                .args(["--target-env", target])
                .arg(&spv),
            &format!("spirv-val {name}"),
        );
        writeln!(
            index,
            "pub const {name}: &[u8] = include_bytes!({:?});",
            spv.display().to_string()
        )
        .unwrap();
    }
    fs::write(out.join("shaders.rs"), index).unwrap();
}
