"""Benchmark output/aji (libaji image API) with its own page tiling on the benchmark_esrgan.py presets."""

from __future__ import annotations

import argparse
import ctypes
import json
import os
import statistics
import time
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import torch
from benchmark import IMAGE_EXTS, ROOT
from benchmark_architectures import ssimulacra2
from benchmark_esrgan import PRESETS, digest, plan_even_grid, png_psnr_metrics
from PIL import Image
from reference.checkpoint import load_checkpoint
from reference.nvml import Nvml, NvmlSampler

AJI_DIR = ROOT / "output" / "aji"
AJI_IMAGE_API_VERSION = 1
AJI_IMG_TENSORRT = 1
AJI_IMG_CUDA = 6
AJI_IMG_LOAD_EVEN_TILES = 2


class AjiImgCreateParams(ctypes.Structure):
    _fields_ = [
        ("api_version", ctypes.c_uint32),
        ("backend", ctypes.c_int32),
        ("device_id", ctypes.c_uint64),
        ("cache_dir", ctypes.c_char_p),
        ("trtexec", ctypes.c_char_p),
        ("trtexec_env", ctypes.c_char_p),
        ("log", ctypes.c_void_p),
        ("log_opaque", ctypes.c_void_p),
    ]


class AjiImgModelParams(ctypes.Structure):
    _fields_ = [
        ("onnx_path", ctypes.c_char_p),
        ("tile_w", ctypes.c_int32),
        ("tile_h", ctypes.c_int32),
        ("overlap", ctypes.c_int32),
        ("flags", ctypes.c_int32),
    ]


class AjiImgModelInfo(ctypes.Structure):
    _fields_ = [
        ("scale", ctypes.c_int32),
        ("in_channels", ctypes.c_int32),
        ("out_channels", ctypes.c_int32),
        ("tile_w", ctypes.c_int32),
        ("tile_h", ctypes.c_int32),
        ("overlap", ctypes.c_int32),
    ]


class AjiImgBuffer(ctypes.Structure):
    _fields_ = [
        ("width", ctypes.c_int32),
        ("height", ctypes.c_int32),
        ("channels", ctypes.c_int32),
        ("stride", ctypes.c_ssize_t),
        ("data", ctypes.POINTER(ctypes.c_uint8)),
    ]


@torch.no_grad()
def export_dynamic_onnx(checkpoint: Path, onnx_path: Path, dtype: torch.dtype) -> None:
    if onnx_path.is_file():
        return
    onnx_path.parent.mkdir(parents=True, exist_ok=True)
    model, _ = load_checkpoint(checkpoint)
    model.eval().to(device="cuda", dtype=dtype)
    sample = torch.zeros((1, 3, 256, 256), dtype=dtype, device="cuda")
    torch.onnx.export(
        model,
        (sample,),
        str(onnx_path),
        dynamo=False,
        opset_version=20,
        input_names=["input"],
        output_names=["output"],
        dynamic_axes={"input": {2: "height", 3: "width"}, "output": {2: "out_height", 3: "out_width"}},
    )
    del model
    torch.cuda.empty_cache()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("preset", choices=sorted(PRESETS))
    parser.add_argument("--backend", choices=("cuda", "tensorrt"), default="cuda")
    parser.add_argument("--dtype", choices=("fp16", "fp32"), default="fp16")
    parser.add_argument("--tile", type=int)
    parser.add_argument("--overlap", type=int)
    parser.add_argument("--tag")
    parser.add_argument("--fp32-dir", type=Path)
    parser.add_argument("--output", type=Path, default=ROOT / "output/esrgan-baselines")
    parser.add_argument(
        "--timing-only",
        action="store_true",
        help="Record speed and VRAM only: no images, SSIMULACRA2 or PSNR. Use for every round after the first.",
    )
    args = parser.parse_args()

    preset = PRESETS[args.preset]
    if args.tile is not None:
        preset = replace(preset, tile=args.tile)
    if args.overlap is not None:
        preset = replace(preset, overlap=args.overlap)
    checkpoint = ROOT / "models" / preset.checkpoint
    inputs_dir = ROOT / "samples" / preset.samples
    paths = sorted(p for p in inputs_dir.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTS)

    base = args.output.resolve() / args.preset / "batch-1"
    dir_name = f"aji-{args.backend}-{args.dtype}-{args.tag}" if args.tag else f"aji-{args.backend}-{args.dtype}"
    directory = base / dir_name
    directory.mkdir(parents=True, exist_ok=True)
    fp32_dir = args.fp32_dir.resolve() if args.fp32_dir else (base / "fp32")

    onnx_path = directory / f"{args.preset}-{args.dtype}-dyn.onnx"
    if args.preset == "dat2-4x" and not onnx_path.is_file():
        # DAT2 builds its attention masks in FP32, so it needs its own FP16 export.
        from benchmark_dat2 import export_dat2_onnx

        if args.dtype != "fp16":
            parser.error("DAT2 runs on libaji in FP16 only")
        export_dat2_onnx(checkpoint, onnx_path)
    export_dynamic_onnx(checkpoint, onnx_path, torch.float16 if args.dtype == "fp16" else torch.float32)

    os.add_dll_directory(str(AJI_DIR.resolve()))  # pyrefly: ignore[missing-attribute]
    os.environ["AJI_IMG_PROFILE"] = "1"
    lib = ctypes.CDLL(str((AJI_DIR / "aji.dll").resolve()))
    lib.aji_img_create.argtypes = [ctypes.POINTER(AjiImgCreateParams), ctypes.c_char_p, ctypes.c_size_t]
    lib.aji_img_create.restype = ctypes.c_void_p
    lib.aji_img_destroy.argtypes = [ctypes.POINTER(ctypes.c_void_p)]
    lib.aji_img_load.argtypes = [ctypes.c_void_p, ctypes.POINTER(AjiImgModelParams)]
    lib.aji_img_load.restype = ctypes.c_void_p
    lib.aji_img_release.argtypes = [ctypes.POINTER(ctypes.c_void_p)]
    lib.aji_img_last_error.argtypes = [ctypes.c_void_p]
    lib.aji_img_last_error.restype = ctypes.c_char_p
    lib.aji_img_model_info_get.argtypes = [ctypes.c_void_p, ctypes.POINTER(AjiImgModelInfo)]
    lib.aji_img_model_info_get.restype = ctypes.c_int32
    lib.aji_img_upscale.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(AjiImgBuffer),
        ctypes.POINTER(AjiImgBuffer),
        ctypes.c_void_p,
        ctypes.c_void_p,
    ]
    lib.aji_img_upscale.restype = ctypes.c_int32

    nvml = Nvml()
    background = nvml.read()

    err_buf = ctypes.create_string_buffer(1024)
    cache_dir = directory / "aji-cache"
    cache_dir.mkdir(exist_ok=True)
    cparams = AjiImgCreateParams(
        api_version=AJI_IMAGE_API_VERSION,
        backend=AJI_IMG_CUDA if args.backend == "cuda" else AJI_IMG_TENSORRT,
        device_id=0,
        cache_dir=str(cache_dir).encode(),
        trtexec=None,
        trtexec_env=None,
        log=None,
        log_opaque=None,
    )
    ctx = lib.aji_img_create(ctypes.byref(cparams), err_buf, len(err_buf))
    if not ctx:
        raise RuntimeError(f"aji_img_create failed: {err_buf.value.decode(errors='replace')}")

    report: dict[str, Any] = {
        "preset": args.preset,
        "backend": f"aji-{args.backend}-{args.dtype}",
        "onnx_sha256": digest(onnx_path),
        "pages": [],
    }
    model = None
    try:
        mparams = AjiImgModelParams(
            onnx_path=str(onnx_path).encode(),
            tile_w=preset.tile,
            tile_h=preset.tile,
            overlap=preset.overlap,
            flags=AJI_IMG_LOAD_EVEN_TILES,
        )
        t0 = time.perf_counter()
        model = lib.aji_img_load(ctx, ctypes.byref(mparams))
        load_s = time.perf_counter() - t0
        if not model:
            msg = lib.aji_img_last_error(ctx)
            raise RuntimeError(f"aji_img_load failed: {msg.decode(errors='replace') if msg else 'unknown'}")
        minfo = AjiImgModelInfo()
        lib.aji_img_model_info_get(model, ctypes.byref(minfo))
        report["load_seconds"] = load_s
        report["model_info"] = {
            "scale": minfo.scale,
            "in_channels": minfo.in_channels,
            "out_channels": minfo.out_channels,
            "tile_w": minfo.tile_w,
            "tile_h": minfo.tile_h,
            "overlap": minfo.overlap,
        }

        # Warmup on first image
        with Image.open(paths[0]) as im:
            rgb0 = np.ascontiguousarray(im.convert("RGB"), dtype=np.uint8)
        out0 = np.empty((rgb0.shape[0] * minfo.scale, rgb0.shape[1] * minfo.scale, 3), dtype=np.uint8)
        ibuf = AjiImgBuffer(
            rgb0.shape[1], rgb0.shape[0], 3, rgb0.strides[0], rgb0.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8))
        )
        obuf = AjiImgBuffer(
            out0.shape[1], out0.shape[0], 3, out0.strides[0], out0.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8))
        )
        rc = lib.aji_img_upscale(model, ctypes.byref(ibuf), ctypes.byref(obuf), None, None)
        if rc != 0:
            msg = lib.aji_img_last_error(ctx)
            raise RuntimeError(f"aji_img_upscale warmup failed ({rc}): {msg.decode(errors='replace') if msg else ''}")

        for path in paths:
            with Image.open(path) as im:
                rgb = np.ascontiguousarray(im.convert("RGB"), dtype=np.uint8)
            h, w, _ = rgb.shape
            _, _, th, tw, coords = plan_even_grid(h, w, preset.tile, preset.overlap)
            out = np.empty((h * minfo.scale, w * minfo.scale, 3), dtype=np.uint8)
            ib = AjiImgBuffer(w, h, 3, rgb.strides[0], rgb.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)))
            ob = AjiImgBuffer(
                out.shape[1], out.shape[0], 3, out.strides[0], out.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8))
            )
            with NvmlSampler(nvml) as mem:
                t_s = time.perf_counter()
                rc = lib.aji_img_upscale(model, ctypes.byref(ib), ctypes.byref(ob), None, None)
                elapsed = time.perf_counter() - t_s
            if rc != 0:
                msg = lib.aji_img_last_error(ctx)
                raise RuntimeError(f"aji_img_upscale failed ({rc}): {msg.decode(errors='replace') if msg else ''}")
            quality: dict[str, float | None] = {}
            if not args.timing_only:
                png = directory / f"{path.stem}.png"
                Image.fromarray(out, "RGB").save(png)
                quality = {
                    "ssimulacra2": ssimulacra2(fp32_dir / png.name, png),
                    **png_psnr_metrics(fp32_dir, path.stem, png),
                }
            vram = mem.report(background["used_mib"])
            row = {
                "image": path.name,
                "height": h,
                "width": w,
                "real_tiles": len(coords),
                "even_tile_hw": [th, tw],
                "total_page_seconds": elapsed,
                "page_ms": elapsed * 1000,
                "input_mpx_per_second": h * w / elapsed / 1e6,
                **quality,
                "vram": vram,
            }
            report["pages"].append(row)
            print(
                f"  {path.name}: {elapsed:.3f}s ({row['input_mpx_per_second']:.3f} MPx/s)"
                + (f", SSIM2={quality['ssimulacra2']:.2f}" if quality else ""),
                flush=True,
            )

        total_s = sum(p["total_page_seconds"] for p in report["pages"])
        total_px = sum(p["height"] * p["width"] for p in report["pages"])
        report["summary"] = {
            "total_page_seconds": total_s,
            "input_mpx_per_second": total_px / total_s / 1e6,
            "median_page_ms": statistics.median(p["page_ms"] for p in report["pages"]),
            "peak_device_mib": max(p["vram"]["device_peak_mib"] for p in report["pages"]),
        }
        if not args.timing_only:
            scores = [p["ssimulacra2"] for p in report["pages"]]
            report["summary"].update(ssimulacra2_mean=statistics.mean(scores), ssimulacra2_min=min(scores))
    finally:
        if model:
            m_ptr = ctypes.c_void_p(model)
            lib.aji_img_release(ctypes.byref(m_ptr))
        c_ptr = ctypes.c_void_p(ctx)
        lib.aji_img_destroy(ctypes.byref(c_ptr))
        nvml.close()

    (directory / "report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"complete: {directory / 'report.json'}", flush=True)


if __name__ == "__main__":
    main()
