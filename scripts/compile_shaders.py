"""Compile pemulih-gambar-vulkan's GLSL shaders into the SPIR-V that is committed to the repository.

Rust builds embed the committed files, so only people who change shaders need the Vulkan SDK.

    python scripts/compile_shaders.py          # rebuild after editing a shader (needs glslc and spirv-val)
    python scripts/compile_shaders.py --check  # verify the committed output is current (no SDK needed)
"""

from __future__ import annotations

import argparse
import hashlib
import os
import shutil
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

CRATE = Path(__file__).resolve().parent.parent / "crates" / "pemulih-gambar-vulkan"
SHADERS = CRATE / "shaders"
OUTPUT = CRATE / "spv"
INDEX = OUTPUT / "shaders.rs"

V12 = "vulkan1.2"
V13 = "vulkan1.3"

# Embedded Rust name -> (source under shaders/ without .comp, target env, space-separated defines).
# Add new shader variants here, then run this script.
VARIANTS: dict[str, tuple[str, str, str]] = {
    "GATERV3_OPS": ("gaterv3/ops", V12, "FLOAT_WEIGHTS"),
    "GATERV3_OPS_HALF": ("gaterv3/ops", V12, "HALF_STORAGE"),
    "GATERV3_NORM": ("gaterv3/norm", V12, "FLOAT_WEIGHTS"),
    "GATERV3_NORM_HALF": ("gaterv3/norm", V12, "HALF_STORAGE"),
    "GATERV3_LOCAL": ("gaterv3/local", V12, "FLOAT_WEIGHTS"),
    "GATERV3_LOCAL_HALF": ("gaterv3/local", V12, "HALF_STORAGE"),
    "GATERV3_MEAN": ("gaterv3/mean", V12, "FLOAT_WEIGHTS"),
    "GATERV3_MEAN_HALF": ("gaterv3/mean", V12, "HALF_STORAGE"),
    "GATERV3_INCEPTION": ("gaterv3/inception", V12, "FLOAT_WEIGHTS"),
    "GATERV3_INCEPTION_HALF": ("gaterv3/inception", V12, "HALF_STORAGE"),
    "GATERV3_ATTENTION": ("gaterv3/attention", V12, "FLOAT_WEIGHTS"),
    "GATERV3_ATTENTION_HALF": ("gaterv3/attention", V12, "HALF_STORAGE"),
    "COMMON_CONV": ("common/conv", V12, ""),
    "COMMON_WINOGRAD": ("common/conv_winograd_reuse", V12, "HALF_STORAGE HALF_MATH"),
    "COMMON_WINOGRAD_FULL_HALF": ("common/conv_winograd_reuse", V12, "HALF_STORAGE HALF_MATH FULL_HALF_ACCUMULATION"),
    "COMMON_WINOGRAD_WIDE": ("common/conv_winograd_reuse", V12, "HALF_STORAGE HALF_MATH WIDE_OUTPUT"),
    "COMMON_WINOGRAD_WIDE_FULL_HALF": (
        "common/conv_winograd_reuse",
        V12,
        "HALF_STORAGE HALF_MATH WIDE_OUTPUT FULL_HALF_ACCUMULATION",
    ),
    "COMMON_WINOGRAD_48": ("common/conv_winograd_reuse", V12, "HALF_STORAGE HALF_MATH WIDE_OUTPUT INPUT_CHANNELS=48"),
    "COMMON_WINOGRAD_48_FULL_HALF": (
        "common/conv_winograd_reuse",
        V12,
        "HALF_STORAGE HALF_MATH WIDE_OUTPUT INPUT_CHANNELS=48 FULL_HALF_ACCUMULATION",
    ),
    "COMMON_WINOGRAD_SPAN": ("common/conv_winograd_reuse", V12, "HALF_STORAGE HALF_MATH FUSE_SPAN"),
    "COMMON_WINOGRAD_SPAN_FULL_HALF": (
        "common/conv_winograd_reuse",
        V12,
        "HALF_STORAGE HALF_MATH FULL_HALF_ACCUMULATION FUSE_SPAN",
    ),
    "COMMON_CONV_FP32": ("common/conv_fp32", V12, ""),
    "COMMON_CONV_FP32_HALO": ("common/conv_fp32_halo", V12, ""),
    "COMMON_CONV_HALF": ("common/conv", V12, "HALF_STORAGE FLOAT_BIAS"),
    "COMMON_CONV_HALF_BIAS": ("common/conv", V12, "HALF_STORAGE"),
    "COMMON_CONV_GEMM": ("common/conv_gemm", V12, "HALF_STORAGE HALF_MATH"),
    "COMMON_CONV_GEMM_MIXED": ("common/conv_gemm", V12, "HALF_STORAGE FLOAT_BIAS"),
    "COMMON_CONV_GEMM_FULL_HALF": ("common/conv_gemm", V12, "HALF_STORAGE HALF_MATH FULL_HALF_ACCUMULATION"),
    "COMMON_CONV_COOPMAT": ("common/conv_coopmat", V13, "HALF_STORAGE HALF_MATH"),
    "COMMON_CONV_COOPMAT_FULL_HALF": ("common/conv_coopmat", V13, "HALF_STORAGE HALF_MATH FULL_HALF_ACCUMULATION"),
    "COMMON_CONV_COOPMAT_HALO": ("common/conv_coopmat_halo", V13, "HALF_STORAGE HALF_MATH"),
    "COMMON_CONV_COOPMAT_HALO_FULL_HALF": (
        "common/conv_coopmat_halo",
        V13,
        "HALF_STORAGE HALF_MATH FULL_HALF_ACCUMULATION",
    ),
    "COMMON_CONV_COOPMAT_HALO16": ("common/conv_coopmat_halo", V13, "HALF_STORAGE HALF_MATH HALO_16X16"),
    "COMMON_CONV_COOPMAT_HALO16_FULL_HALF": (
        "common/conv_coopmat_halo",
        V13,
        "HALF_STORAGE HALF_MATH HALO_16X16 FULL_HALF_ACCUMULATION",
    ),
    "COMMON_CONV_COOPMAT_MIXED": ("common/conv_coopmat", V13, "HALF_STORAGE HALF_MATH FLOAT_BIAS"),
    "COMMON_CONV_COOPMAT_HALO_MIXED": ("common/conv_coopmat_halo", V13, "HALF_STORAGE HALF_MATH FLOAT_BIAS"),
    "COMMON_CONV_COOPMAT_HALO16_MIXED": (
        "common/conv_coopmat_halo",
        V13,
        "HALF_STORAGE HALF_MATH HALO_16X16 FLOAT_BIAS",
    ),
    "COMMON_CONV_COOPMAT_OUT_FP32": ("common/conv_coopmat", V13, "HALF_STORAGE HALF_MATH OUT_FP32 FLOAT_BIAS"),
    "COMMON_CONV_GEMM_OUT_FP32": ("common/conv_gemm", V12, "HALF_STORAGE FLOAT_BIAS OUT_FP32"),
    "COMMON_CONV_GEMM_HALF_OUT_FP32": ("common/conv_gemm", V12, "HALF_STORAGE HALF_MATH FLOAT_BIAS OUT_FP32"),
    "SMOSR_OPS": ("smosr/ops", V12, ""),
    "SMOSR_OPS_HALF": ("smosr/ops", V12, "HALF_STORAGE"),
    "GATERV2_OPS": ("gaterv2/ops", V12, ""),
    "GATERV2_OPS_HALF": ("gaterv2/ops", V12, "HALF_STORAGE"),
    "GATERV2_NORM": ("gaterv2/norm", V12, ""),
    "GATERV2_NORM_HALF": ("gaterv2/norm", V12, "HALF_STORAGE"),
    "GATERV2_LOCAL_GATE": ("gaterv2/local_gate", V12, ""),
    "GATERV2_LOCAL_GATE_HALF": ("gaterv2/local_gate", V12, "HALF_STORAGE"),
    "GATERV2_POOL_PROJECT": ("gaterv2/pool_project", V12, ""),
    "GATERV2_POOL_PROJECT_HALF": ("gaterv2/pool_project", V12, "HALF_STORAGE"),
    "GATERV2_INCEPTION": ("gaterv2/inception", V12, ""),
    "GATERV2_INCEPTION_HALF": ("gaterv2/inception", V12, "HALF_STORAGE"),
    "GATERV2_ATTN_PREPARE": ("gaterv2/attn_prepare", V12, ""),
    "GATERV2_ATTN_PREPARE_HALF": ("gaterv2/attn_prepare", V12, "HALF_STORAGE"),
    "GATERV2_ATTN_REDUCE": ("gaterv2/attn_reduce", V12, ""),
    "GATERV2_ATTN_REDUCE_HALF": ("gaterv2/attn_reduce", V12, "HALF_STORAGE"),
    "GATERV2_ATTN_GATE": ("gaterv2/attn_gate", V12, ""),
    "GATERV2_ATTN_GATE_HALF": ("gaterv2/attn_gate", V12, "HALF_STORAGE"),
    "FIGSR_OPS": ("figsr/ops", V12, ""),
    "FIGSR_OPS_HALF": ("figsr/ops", V12, "HALF_STORAGE"),
    "FIGSR_NORM": ("figsr/norm", V12, ""),
    "FIGSR_NORM_HALF": ("figsr/norm", V12, "HALF_STORAGE"),
    "FIGSR_FFT_ROWS": ("figsr/fft_rows", V12, ""),
    "FIGSR_FFT_ROWS_HALF": ("figsr/fft_rows", V12, "HALF_STORAGE"),
    "FIGSR_FFT_COLS": ("figsr/fft_cols", V12, ""),
    "FIGSR_FFT_COLS_HALF": ("figsr/fft_cols", V12, "HALF_STORAGE"),
    "FIGSR_SPATIAL_CONV": ("figsr/spatial_conv", V12, ""),
    "FIGSR_SPATIAL_CONV_HALF": ("figsr/spatial_conv", V12, "HALF_STORAGE"),
    "FIGSR_SPATIAL_CONV_HALF_MATH": ("figsr/spatial_conv", V12, "HALF_STORAGE HALF_MATH"),
    "FIGSR_FFT_STOCKHAM": ("figsr/fft_stockham", V12, ""),
    "FIGSR_FFT_STOCKHAM_HALF": ("figsr/fft_stockham", V12, "HALF_STORAGE"),
    "FIGSR_SPECTRAL_NORM": ("figsr/spectral_norm", V12, ""),
    "FIGSR_SPECTRAL_NORM_HALF": ("figsr/spectral_norm", V12, "HALF_STORAGE"),
    "FIGSR_SPECTRAL_FPE": ("figsr/spectral_fpe", V12, ""),
    "FIGSR_SPECTRAL_FPE_HALF": ("figsr/spectral_fpe", V12, "HALF_STORAGE"),
    "MOESR_OPS": ("moesr/ops", V12, ""),
    "MOESR_OPS_HALF": ("moesr/ops", V12, "HALF_STORAGE"),
    "MOESR_NORM": ("moesr/norm", V12, ""),
    "MOESR_NORM_HALF": ("moesr/norm", V12, "HALF_STORAGE"),
    "MOESR_GATE_FUSED": ("moesr/gate_fused", V12, ""),
    "MOESR_GATE_FUSED_HALF": ("moesr/gate_fused", V12, "HALF_STORAGE"),
    "MOESR_GATE_MISH": ("moesr/gate_mish", V12, ""),
    "MOESR_GATE_MISH_HALF": ("moesr/gate_mish", V12, "HALF_STORAGE"),
    "MOSR_OPS": ("mosr/ops", V12, ""),
    "MOSR_OPS_HALF": ("mosr/ops", V12, "HALF_STORAGE"),
    "MOSR_NORM": ("mosr/norm", V12, ""),
    "MOSR_NORM_HALF": ("mosr/norm", V12, "HALF_STORAGE"),
    "MOSR_GATE_SPLIT": ("mosr/gate_split", V12, ""),
    "MOSR_GATE_SPLIT_HALF": ("mosr/gate_split", V12, "HALF_STORAGE"),
    "MOSR_DW_CONV": ("mosr/dw_conv", V12, ""),
    "MOSR_DW_CONV_HALF": ("mosr/dw_conv", V12, "HALF_STORAGE"),
    "MOSR_DW_CONV_K7_HALF": ("mosr/dw_conv", V12, "HALF_STORAGE FIXED_K=7"),
    "MOSR_DW_CONV_K17_HALF": ("mosr/dw_conv", V12, "HALF_STORAGE FIXED_K=17"),
    "GFISRV2_OPS": ("gfisrv2/ops", V12, ""),
    "GFISRV2_OPS_HALF": ("gfisrv2/ops", V12, "HALF_STORAGE"),
    "GFISRV2_NORM": ("gfisrv2/norm", V12, ""),
    "GFISRV2_NORM_HALF": ("gfisrv2/norm", V12, "HALF_STORAGE"),
    "GFISRV2_FFT": ("gfisrv2/fft", V12, ""),
    "GFISRV2_FFT_HALF": ("gfisrv2/fft", V12, "HALF_STORAGE"),
    "GFISRV2_SPECTRAL": ("gfisrv2/spectral", V12, ""),
    "GFISRV2_SPECTRAL_HALF": ("gfisrv2/spectral", V12, "HALF_STORAGE"),
    "GFISRV2_CONV_EXPAND": ("gfisrv2/conv", V13, "HALF_STORAGE HALF_MATH EXPAND BN=32"),
    "GFISRV2_CONV_EXPAND_FULL_HALF": (
        "gfisrv2/conv",
        V13,
        "HALF_STORAGE HALF_MATH EXPAND BN=64 FULL_HALF_ACCUMULATION",
    ),
    "GFISRV2_CONV_PROJECT": ("gfisrv2/conv", V13, "HALF_STORAGE HALF_MATH BN=48"),
    "GFISRV2_CONV_PROJECT_FULL_HALF": ("gfisrv2/conv", V13, "HALF_STORAGE HALF_MATH BN=48 FULL_HALF_ACCUMULATION"),
    "GFISRV2_GATE": ("gfisrv2/gate", V12, ""),
    "GFISRV2_GATE_HALF": ("gfisrv2/gate", V12, "HALF_STORAGE"),
    "COMMON_UPSCALE_OPS": ("common/upscale_ops", V12, ""),
    "COMMON_UPSCALE_OPS_HALF": ("common/upscale_ops", V12, "HALF_STORAGE"),
    "ESRGAN_GROWTH_64": ("esrgan/conv", V13, "HALF_STORAGE HALF_MATH CIN=64 COUT=32"),
    "ESRGAN_GROWTH_64_FULL_HALF": ("esrgan/conv", V13, "HALF_STORAGE HALF_MATH CIN=64 COUT=32 FULL_HALF_ACCUMULATION"),
    "ESRGAN_GROWTH_96": ("esrgan/conv", V13, "HALF_STORAGE HALF_MATH CIN=96 COUT=32"),
    "ESRGAN_GROWTH_96_FULL_HALF": ("esrgan/conv", V13, "HALF_STORAGE HALF_MATH CIN=96 COUT=32 FULL_HALF_ACCUMULATION"),
    "ESRGAN_GROWTH_128": ("esrgan/conv", V13, "HALF_STORAGE HALF_MATH CIN=128 COUT=32"),
    "ESRGAN_GROWTH_128_FULL_HALF": (
        "esrgan/conv",
        V13,
        "HALF_STORAGE HALF_MATH CIN=128 COUT=32 FULL_HALF_ACCUMULATION",
    ),
    "ESRGAN_GROWTH_160": ("esrgan/conv", V13, "HALF_STORAGE HALF_MATH CIN=160 COUT=32"),
    "ESRGAN_GROWTH_160_FULL_HALF": (
        "esrgan/conv",
        V13,
        "HALF_STORAGE HALF_MATH CIN=160 COUT=32 FULL_HALF_ACCUMULATION",
    ),
    "ESRGAN_RESIDUAL": ("esrgan/conv", V13, "HALF_STORAGE HALF_MATH CIN=192 COUT=64 RESIDUAL"),
    "ESRGAN_RESIDUAL_FULL_HALF": (
        "esrgan/conv",
        V13,
        "HALF_STORAGE HALF_MATH CIN=192 COUT=64 RESIDUAL FULL_HALF_ACCUMULATION",
    ),
    "ESRGAN_BODY": ("esrgan/conv", V13, "HALF_STORAGE HALF_MATH CIN=64 COUT=64 RESIDUAL"),
    "ESRGAN_BODY_FULL_HALF": (
        "esrgan/conv",
        V13,
        "HALF_STORAGE HALF_MATH CIN=64 COUT=64 RESIDUAL FULL_HALF_ACCUMULATION",
    ),
    "ESRGAN_LEAKY": ("esrgan/conv", V13, "HALF_STORAGE HALF_MATH CIN=64 COUT=64"),
    "ESRGAN_UPCONV": ("esrgan/conv", V13, "HALF_STORAGE HALF_MATH CIN=64 COUT=64 UPCONV"),
    "ESRGAN_TAIL": ("common/conv_tail", V13, "HALF_STORAGE HALF_MATH CIN=64 COUT=16"),
    "SPAN_TAIL": ("common/conv_tail", V13, "HALF_STORAGE HALF_MATH CIN=48 COUT=16"),
    "SPAN_SILU": ("span/conv", V13, "HALF_STORAGE HALF_MATH"),
    "SPAN_SILU_FULL_HALF": ("span/conv", V13, "HALF_STORAGE HALF_MATH FULL_HALF_ACCUMULATION"),
    "SPAN_GATE": ("span/conv", V13, "HALF_STORAGE HALF_MATH GATE"),
    "SPAN_GATE_FULL_HALF": ("span/conv", V13, "HALF_STORAGE HALF_MATH GATE FULL_HALF_ACCUMULATION"),
    "SPAN_MIX": ("span/conv", V13, "HALF_STORAGE HALF_MATH MIX"),
    "SPAN_MIX_FULL_HALF": ("span/conv", V13, "HALF_STORAGE HALF_MATH MIX FULL_HALF_ACCUMULATION"),
    "COMMON_TOKEN_OPS": ("common/token_ops", V12, ""),
    "COMMON_TOKEN_OPS_HALF": ("common/token_ops", V12, "HALF_STORAGE"),
    "FDAT_M_NORM_ATTENTION": (
        "fdat/window",
        V13,
        "HALF_STORAGE HALF_MATH HEADS=4 TILE_W=8 NORM_ATTENTION FLOAT_RESIDUAL",
    ),
    "FDAT_M_NORM_ATTENTION_FULL_HALF": (
        "fdat/window",
        V13,
        "HALF_STORAGE HALF_MATH HEADS=4 TILE_W=8 NORM_ATTENTION FULL_HALF_ACCUMULATION",
    ),
    "FDAT_M_PROJECT": (
        "fdat/window",
        V13,
        "HALF_STORAGE HALF_MATH HEADS=4 TILE_W=16 PROJECT FLOAT_RESIDUAL ROLL_ROWS ROLL_PARTS",
    ),
    "FDAT_M_PROJECT_FULL_HALF": (
        "fdat/window",
        V13,
        "HALF_STORAGE HALF_MATH HEADS=4 TILE_W=16 PROJECT FULL_HALF_ACCUMULATION ROLL_ROWS",
    ),
    "FDAT_M_PROJECT_CHANNEL": (
        "fdat/window",
        V13,
        "HALF_STORAGE HALF_MATH HEADS=4 TILE_W=16 PROJECT CHANNEL FLOAT_RESIDUAL ROLL_PLANES ROLL_GROUPS",
    ),
    "FDAT_M_PROJECT_CHANNEL_FULL_HALF": (
        "fdat/window",
        V13,
        "HALF_STORAGE HALF_MATH HEADS=4 TILE_W=16 PROJECT CHANNEL FULL_HALF_ACCUMULATION",
    ),
    "FDAT_M_FFN": ("fdat/window", V13, "HALF_STORAGE HALF_MATH HEADS=4 TILE_W=16 FFN FLOAT_RESIDUAL ROLL_PARTS"),
    "FDAT_M_FFN_FULL_HALF": (
        "fdat/window",
        V13,
        "HALF_STORAGE HALF_MATH HEADS=4 TILE_W=16 FFN FULL_HALF_ACCUMULATION ROLL_PARTS ROLL_GROUPS",
    ),
    "FDAT_M_FFN_GRAM": (
        "fdat/window",
        V13,
        "HALF_STORAGE HALF_MATH HEADS=4 TILE_W=16 FFN GRAM FLOAT_RESIDUAL ROLL_PARTS",
    ),
    "FDAT_M_FFN_GRAM_FULL_HALF": (
        "fdat/window",
        V13,
        "HALF_STORAGE HALF_MATH HEADS=4 TILE_W=16 FFN GRAM FULL_HALF_ACCUMULATION ROLL_PLANES ROLL_PARTS",
    ),
    "FDAT_M_FFN_ATTENTION": (
        "fdat/window",
        V13,
        "HALF_STORAGE HALF_MATH HEADS=4 TILE_W=8 FFN ATTENTION FLOAT_RESIDUAL",
    ),
    "FDAT_M_FFN_ATTENTION_FULL_HALF": (
        "fdat/window",
        V13,
        "HALF_STORAGE HALF_MATH HEADS=4 TILE_W=8 FFN ATTENTION FULL_HALF_ACCUMULATION",
    ),
    "FDAT_M_CONV": (
        "common/chunk_conv",
        V13,
        "HALF_STORAGE HALF_MATH CIN=128 OUT_CHANNELS=128 SHORTCUT FLOAT_SHORTCUT FLOAT_OUTPUT",
    ),
    "FDAT_M_CONV_FULL_HALF": (
        "common/chunk_conv",
        V13,
        "HALF_STORAGE HALF_MATH CIN=128 OUT_CHANNELS=128 SHORTCUT FULL_HALF_ACCUMULATION",
    ),
    "FDAT_M_CONV_HALF": (
        "common/chunk_conv",
        V13,
        "HALF_STORAGE HALF_MATH CIN=128 OUT_CHANNELS=128 SHORTCUT FLOAT_SHORTCUT",
    ),
    "FDAT_M_UPSAMPLE": ("common/chunk_conv", V13, "HALF_STORAGE HALF_MATH CIN=128 OUT_CHANNELS=128 UPCONV GELU"),
    "FDAT_XL_NORM_ATTENTION": (
        "fdat/window",
        V13,
        "HALF_STORAGE HALF_MATH HEADS=6 TILE_W=8 NORM_ATTENTION FLOAT_RESIDUAL ROLL_PLANES ROLL_ROWS ROLL_PARTS",
    ),
    "FDAT_XL_NORM_ATTENTION_FULL_HALF": (
        "fdat/window",
        V13,
        "HALF_STORAGE HALF_MATH HEADS=6 TILE_W=8 NORM_ATTENTION FULL_HALF_ACCUMULATION",
    ),
    "FDAT_XL_PROJECT": (
        "fdat/window",
        V13,
        "HALF_STORAGE HALF_MATH HEADS=6 TILE_W=16 PROJECT FLOAT_RESIDUAL ROLL_PLANES ROLL_ROWS",
    ),
    "FDAT_XL_PROJECT_FULL_HALF": ("fdat/window", V13, "HALF_STORAGE HALF_MATH HEADS=6 TILE_W=16 PROJECT ROLL_PLANES"),
    "FDAT_XL_PROJECT_CHANNEL": (
        "fdat/window",
        V13,
        "HALF_STORAGE HALF_MATH HEADS=6 TILE_W=16 PROJECT CHANNEL FLOAT_RESIDUAL ROLL_PLANES ROLL_ROWS ROLL_PARTS",
    ),
    "FDAT_XL_PROJECT_CHANNEL_FULL_HALF": (
        "fdat/window",
        V13,
        "HALF_STORAGE HALF_MATH HEADS=6 TILE_W=16 PROJECT CHANNEL ROLL_PLANES ROLL_ROWS ROLL_PARTS",
    ),
    "FDAT_XL_FFN": ("fdat/window", V13, "HALF_STORAGE HALF_MATH HEADS=6 TILE_W=16 FFN FLOAT_RESIDUAL ROLL_PARTS"),
    "FDAT_XL_FFN_FULL_HALF": (
        "fdat/window",
        V13,
        "HALF_STORAGE HALF_MATH HEADS=6 TILE_W=16 FFN FULL_HALF_ACCUMULATION ROLL_PARTS",
    ),
    "FDAT_XL_FFN_GRAM": (
        "fdat/window",
        V13,
        "HALF_STORAGE HALF_MATH HEADS=6 TILE_W=16 FFN GRAM FLOAT_RESIDUAL ROLL_ROWS ROLL_PARTS ROLL_GROUPS",
    ),
    "FDAT_XL_FFN_GRAM_FULL_HALF": (
        "fdat/window",
        V13,
        "HALF_STORAGE HALF_MATH HEADS=6 TILE_W=16 FFN GRAM FULL_HALF_ACCUMULATION ROLL_PARTS ROLL_GROUPS",
    ),
    "FDAT_XL_FFN_ATTENTION": (
        "fdat/window",
        V13,
        "HALF_STORAGE HALF_MATH HEADS=6 TILE_W=8 FFN ATTENTION FLOAT_RESIDUAL "
        "ROLL_PLANES ROLL_ROWS ROLL_STAGING ROLL_GROUPS",
    ),
    "FDAT_XL_FFN_ATTENTION_FULL_HALF": (
        "fdat/window",
        V13,
        "HALF_STORAGE HALF_MATH HEADS=6 TILE_W=8 FFN ATTENTION FULL_HALF_ACCUMULATION "
        "ROLL_PLANES ROLL_STAGING ROLL_GROUPS",
    ),
    "FDAT_XL_CONV": (
        "common/chunk_conv",
        V13,
        "HALF_STORAGE HALF_MATH CIN=192 OUT_CHANNELS=192 SHORTCUT FLOAT_SHORTCUT FLOAT_OUTPUT",
    ),
    "FDAT_XL_CONV_FULL_HALF": (
        "common/chunk_conv",
        V13,
        "HALF_STORAGE HALF_MATH CIN=192 OUT_CHANNELS=192 SHORTCUT FULL_HALF_ACCUMULATION",
    ),
    "FDAT_XL_CONV_HALF": (
        "common/chunk_conv",
        V13,
        "HALF_STORAGE HALF_MATH CIN=192 OUT_CHANNELS=192 SHORTCUT FLOAT_SHORTCUT",
    ),
    "FDAT_XL_UPSAMPLE": ("common/chunk_conv", V13, "HALF_STORAGE HALF_MATH CIN=192 OUT_CHANNELS=192 UPCONV GELU"),
    "FDAT_BRANCH": ("common/branch", V13, "HALF_STORAGE"),
    "DAT2_FIRST_NORM": ("dat2/window", V13, "HALF_STORAGE HALF_MATH HEADS=6 AFFINE FLOAT_RESIDUAL"),
    "DAT2_FIRST_NORM_FULL_HALF": ("dat2/window", V13, "HALF_STORAGE HALF_MATH HEADS=6 AFFINE FULL_HALF_ACCUMULATION"),
    "DAT2_LAST_NORM": ("dat2/window", V13, "HALF_STORAGE HALF_MATH HEADS=6 AFFINE LAST FLOAT_RESIDUAL"),
    "DAT2_LAST_NORM_FULL_HALF": (
        "dat2/window",
        V13,
        "HALF_STORAGE HALF_MATH HEADS=6 AFFINE LAST FULL_HALF_ACCUMULATION",
    ),
    "DAT2_NORM": ("dat2/window", V13, "HALF_STORAGE HALF_MATH HEADS=6 NORM FLOAT_RESIDUAL ROLL_PLANES"),
    "DAT2_NORM_FULL_HALF": (
        "dat2/window",
        V13,
        "HALF_STORAGE HALF_MATH HEADS=6 NORM FULL_HALF_ACCUMULATION ROLL_PLANES ROLL_PARTS",
    ),
    "DAT2_PROJECT": ("dat2/window", V13, "HALF_STORAGE HALF_MATH HEADS=6 PROJECT FLOAT_RESIDUAL ROLL_ROWS ROLL_PARTS"),
    "DAT2_PROJECT_FULL_HALF": (
        "dat2/window",
        V13,
        "HALF_STORAGE HALF_MATH HEADS=6 PROJECT FULL_HALF_ACCUMULATION ROLL_ROWS",
    ),
    "DAT2_PROJECT_CHANNEL": (
        "dat2/window",
        V13,
        "HALF_STORAGE HALF_MATH HEADS=6 PROJECT CHANNEL FLOAT_RESIDUAL ROLL_ROWS ROLL_GROUPS",
    ),
    "DAT2_PROJECT_CHANNEL_FULL_HALF": (
        "dat2/window",
        V13,
        "HALF_STORAGE HALF_MATH HEADS=6 PROJECT CHANNEL FULL_HALF_ACCUMULATION ROLL_ROWS",
    ),
    "DAT2_FFN": ("dat2/window", V13, "HALF_STORAGE HALF_MATH HEADS=6 FFN FLOAT_RESIDUAL ROLL_PLANES"),
    "DAT2_FFN_FULL_HALF": (
        "dat2/window",
        V13,
        "HALF_STORAGE HALF_MATH HEADS=6 FFN FULL_HALF_ACCUMULATION ROLL_PLANES ROLL_GROUPS",
    ),
    "DAT2_FFN_QKV": ("dat2/window", V13, "HALF_STORAGE HALF_MATH HEADS=6 FFN QKV FLOAT_RESIDUAL ROLL_PLANES"),
    "DAT2_FFN_QKV_FULL_HALF": ("dat2/window", V13, "HALF_STORAGE HALF_MATH HEADS=6 FFN QKV ROLL_PLANES"),
    "DAT2_FFN_GRAM": (
        "dat2/window",
        V13,
        "HALF_STORAGE HALF_MATH HEADS=6 FFN GRAM FLOAT_RESIDUAL ROLL_ROWS ROLL_GROUPS",
    ),
    "DAT2_FFN_GRAM_FULL_HALF": (
        "dat2/window",
        V13,
        "HALF_STORAGE HALF_MATH HEADS=6 FFN GRAM FULL_HALF_ACCUMULATION ROLL_PLANES ROLL_GROUPS",
    ),
    "DAT2_ATTENTION": ("dat2/attention", V13, "HALF_STORAGE HALF_MATH"),
    "DAT2_ATTENTION_FULL_HALF": ("dat2/attention", V13, "HALF_STORAGE HALF_MATH FULL_HALF_ACCUMULATION"),
    "DAT2_BRANCH": ("common/branch", V13, "HALF_STORAGE BIAS"),
    "DAT2_BEFORE_UP": ("common/chunk_conv", V13, "HALF_STORAGE HALF_MATH CIN=192 OUT_CHANNELS=64 LEAKY"),
    "DAT2_BEFORE_UP_FULL_HALF": (
        "common/chunk_conv",
        V13,
        "HALF_STORAGE HALF_MATH CIN=192 OUT_CHANNELS=64 LEAKY FULL_HALF_ACCUMULATION",
    ),
    "DAT2_UPSAMPLE": ("common/chunk_conv", V13, "HALF_STORAGE HALF_MATH CIN=64 OUT_CHANNELS=64 SHUFFLE"),
    "DAT2_UPSAMPLE_FULL_HALF": (
        "common/chunk_conv",
        V13,
        "HALF_STORAGE HALF_MATH CIN=64 OUT_CHANNELS=64 SHUFFLE FULL_HALF_ACCUMULATION",
    ),
    "DAT2_OPS": ("dat2/ops", V12, ""),
    "DAT2_OPS_HALF": ("dat2/ops", V12, "HALF_STORAGE"),
    "TILING": ("tiling", V12, ""),
}


def source_hash() -> str:
    """Hash every input of the build, ignoring checkout line endings."""
    digest = hashlib.sha256(repr(sorted(VARIANTS.items())).encode())
    for path in sorted(SHADERS.rglob("*"), key=lambda p: p.as_posix()):
        if path.suffix in {".comp", ".glsl"}:
            digest.update(path.relative_to(SHADERS).as_posix().encode() + b"\0")
            digest.update(path.read_bytes().replace(b"\r\n", b"\n") + b"\0")
    return digest.hexdigest()


def spv_path(name: str) -> str:
    """Path under spv/: the source's folder, with the family prefix dropped from the file name."""
    folder = Path(VARIANTS[name][0]).parent
    return (folder / f"{name.lower().removeprefix(f'{folder.name}_')}.spv").as_posix()


def render_index() -> str:
    lines = [
        "// @generated by scripts/compile_shaders.py. Do not edit.",
        f"// source-sha256: {source_hash()}",
        "/// Hash of the shader sources this SPIR-V was built from (keys the pipeline cache file).",
        f'pub const SOURCE_SHA256: &str = "{source_hash()}";',
    ]
    lines += [f'pub const {name}: &[u8] = include_bytes!("{spv_path(name)}");' for name in VARIANTS]
    return "\n".join(lines) + "\n"


def check() -> int:
    current = INDEX.is_file() and INDEX.read_text(encoding="utf-8") == render_index()
    missing = [name for name in VARIANTS if not (OUTPUT / spv_path(name)).is_file()]
    if current and not missing:
        print(f"Shaders are up to date ({len(VARIANTS)} variants).")
        return 0
    print("Committed SPIR-V is out of date; run: python scripts/compile_shaders.py", file=sys.stderr)
    return 1


def find_tool(name: str) -> str:
    """Look in $VULKAN_SDK first, then PATH."""
    if sdk := os.environ.get("VULKAN_SDK"):
        for folder in ("Bin", "bin"):
            if found := shutil.which(name, path=str(Path(sdk) / folder)):
                return found
    if found := shutil.which(name):
        return found
    sys.exit(f"{name} not found: install the Vulkan SDK and set VULKAN_SDK, or add it to PATH.")


def compile_variant(glslc: str, spirv_val: str, name: str, out: Path) -> str | None:
    """Compile and validate one variant, returning the tool output on failure."""
    source, target, defines = VARIANTS[name]
    spv = out / spv_path(name)
    spv.parent.mkdir(exist_ok=True)
    commands = (
        [glslc, f"--target-env={target}", "-O", "-I", str(SHADERS)]
        + [f"-D{define}" for define in defines.split()]
        + [str(SHADERS / f"{source}.comp"), "-o", str(spv)],
        [spirv_val, "--target-env", target, str(spv)],
    )
    for command in commands:
        result = subprocess.run(command, capture_output=True, text=True, check=False)
        if result.returncode != 0:
            return f"{name} ({Path(command[0]).stem}):\n{result.stdout}{result.stderr}"
    return None


def build(jobs: int) -> int:
    glslc, spirv_val = find_tool("glslc"), find_tool("spirv-val")
    # Build into a temporary folder so a failed compile leaves the committed output alone.
    with tempfile.TemporaryDirectory() as temp:
        out = Path(temp)
        with ThreadPoolExecutor(jobs) as pool:
            errors = [e for e in pool.map(lambda n: compile_variant(glslc, spirv_val, n, out), VARIANTS) if e]
        if errors:
            print("\n".join(errors), file=sys.stderr)
            print(f"{len(errors)} of {len(VARIANTS)} variants failed; nothing was written.", file=sys.stderr)
            return 1
        for stale in OUTPUT.rglob("*.spv"):
            stale.unlink()
        shutil.copytree(out, OUTPUT, dirs_exist_ok=True)
    INDEX.write_text(render_index(), encoding="utf-8", newline="\n")
    print(f"Wrote {len(VARIANTS)} shaders to {OUTPUT}")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--check", action="store_true", help="only verify that the committed output is current")
    parser.add_argument("-j", "--jobs", type=int, default=os.cpu_count() or 1, help="parallel compiles")
    args = parser.parse_args()
    return check() if args.check else build(args.jobs)


if __name__ == "__main__":
    sys.exit(main())
