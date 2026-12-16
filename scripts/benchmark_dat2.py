"""Benchmark DAT2 on illustration samples with Torch FP32, libaji FP16, and native CUDA."""

from __future__ import annotations

import argparse
import ctypes
import json
import math
import os
import platform
import statistics
import time
import traceback
from importlib.metadata import version
from pathlib import Path
from typing import Any

import numpy as np
import torch
from benchmark import IMAGE_EXTS, ROOT
from benchmark_architectures import comparison, digest, ssimulacra2
from benchmark_esrgan_aji import (
    AJI_DIR,
    AJI_IMG_CUDA,
    AJI_IMG_LOAD_EVEN_TILES,
    AjiImgBuffer,
    AjiImgCreateParams,
    AjiImgModelInfo,
    AjiImgModelParams,
)
from PIL import Image
from reference.checkpoint import load_checkpoint
from reference.nvml import Nvml, NvmlSampler
from torch import Tensor

from pemulih_gambar import InferenceSession, SessionOptions, peek_model

DEFAULT_MODEL = Path("models/illustjanai/4x_IllustrationJaNai_V3detail_DAT2_28k_bf16.safetensors")
DEFAULT_SAMPLES = Path("samples/4x-test")
DEFAULT_NATIVE_MODEL = Path("output/native/illustjanai_dat2_4x.ummodel")
DEFAULT_ONNX = Path("output/dat2-baselines/onnx/dat2-fp16-dyn.onnx")
SCALE = 4
TILE = 256
BACKENDS = ("fp32", "libaji", "native-fp32", "native-mixed", "native-fp16")


def tile_coordinates(height: int, width: int, tile: int) -> list[tuple[int, int, int, int]]:
    coords: list[tuple[int, int, int, int]] = []
    for top in range(0, height, tile):
        for left in range(0, width, tile):
            coords.append((top, left, min(tile, height - top), min(tile, width - left)))
    return coords


def tile_nchw(rgb: np.ndarray, top: int, left: int, th: int, tw: int, tile: int) -> np.ndarray:
    patch = np.ones((3, tile, tile), dtype=np.float32)
    patch[:, :th, :tw] = rgb[top : top + th, left : left + tw].transpose(2, 0, 1).astype(np.float32) / np.float32(255)
    return np.ascontiguousarray(patch[None, ...])


def tile_u8(rgb: np.ndarray, top: int, left: int, th: int, tw: int, tile: int) -> np.ndarray:
    patch = np.full((tile, tile, 3), 255, dtype=np.uint8)
    patch[:th, :tw] = rgb[top : top + th, left : left + tw]
    return np.ascontiguousarray(patch)


def quantize_nchw(page: np.ndarray) -> np.ndarray:
    rgb = page[0].transpose(1, 2, 0)
    return np.clip(rgb * 255.0 + 0.5, 0.0, 255.0).astype(np.uint8)


def save_float_png(page: np.ndarray, path: Path) -> None:
    Image.fromarray(quantize_nchw(page), "RGB").save(path)


def png_psnr_metrics(fp32_dir: Path, stem: str, candidate_png: Path) -> dict[str, float | None]:
    with Image.open(candidate_png) as im:
        cand = np.transpose(np.asarray(im.convert("RGB"), dtype=np.float32) / 255.0, (2, 0, 1))[None, ...]
    metrics: dict[str, float | None] = {}
    ref_png = fp32_dir / f"{stem}.png"
    if ref_png.is_file():
        with Image.open(ref_png) as im:
            ref = np.transpose(np.asarray(im.convert("RGB"), dtype=np.float32) / 255.0, (2, 0, 1))[None, ...]
        metrics["psnr_vs_fp32_png_db"] = comparison(cand, ref)["psnr_db"]
    ref_npy = fp32_dir / f"{stem}.npy"
    if ref_npy.is_file():
        raw = np.clip(np.load(ref_npy, mmap_mode="r"), 0.0, 1.0)
        metrics["psnr_vs_fp32_npy_db"] = comparison(cand, raw)["psnr_db"]
    return metrics


def summarize_pages(pages: list[dict[str, Any]], *, tiled: bool) -> dict[str, Any]:
    elapsed = sum(page["batch_inference_seconds"] for page in pages)
    summary: dict[str, Any] = {
        "batch_inference_seconds": elapsed,
        "batch_input_mpx_per_second": sum(page["input_pixels"] for page in pages) / elapsed / 1e6,
        "real_tiles": sum(page["real_tiles"] for page in pages),
        "median_image_inference_ms": statistics.median(page["batch_inference_seconds"] * 1000 for page in pages),
    }
    if not tiled:
        latencies = [item["milliseconds"] for page in pages for item in page["batch1_tile_latency"]]
        summary.update(
            average_batch1_tile_latency_ms=statistics.mean(latencies),
            median_batch1_tile_latency_ms=statistics.median(latencies),
            median_image_average_batch1_tile_latency_ms=statistics.median(
                page["average_batch1_tile_latency_ms"] for page in pages
            ),
        )
    if all("ssimulacra2" in page for page in pages):
        summary["ssimulacra2_mean"] = statistics.mean(page["ssimulacra2"] for page in pages)
        summary["ssimulacra2_min"] = min(page["ssimulacra2"] for page in pages)
    if all("mse" in page for page in pages):
        values = sum(page["values"] for page in pages)
        mse = sum(page["mse"] * page["values"] for page in pages) / values
        summary["mse"] = mse
        summary["psnr_db"] = -10 * math.log10(mse) if mse else None
        summary["max_abs"] = max(page["max_abs"] for page in pages)
    if all("psnr_vs_fp32_png_db" in page for page in pages):
        summary["psnr_vs_fp32_png_db_mean"] = statistics.mean(page["psnr_vs_fp32_png_db"] for page in pages)
        summary["psnr_vs_fp32_npy_db_mean"] = statistics.mean(page["psnr_vs_fp32_npy_db"] for page in pages)
    if all("vram" in page for page in pages):
        summary["peak_device_used_mib"] = max(page["vram"]["device_peak_mib"] for page in pages)
        summary["peak_above_background_mib"] = max(page["vram"]["peak_above_background_mib"] for page in pages)
    return summary


def save_report(report: dict[str, Any], directory: Path) -> None:
    path = directory / "report.json"
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    tmp.replace(path)


def export_dat2_onnx(checkpoint: Path, onnx_path: Path) -> None:
    from resselt.archs.dat.arch import Adaptive_Spatial_Attention

    model, _ = load_checkpoint(checkpoint)
    model.eval().to(device="cuda", dtype=torch.float16)
    original = Adaptive_Spatial_Attention.calculate_mask

    def calculate_mask_half(self: Any, height: int, width: int) -> tuple[Tensor, Tensor]:
        masks = original(self, height, width)
        return masks[0].half(), masks[1].half()

    Adaptive_Spatial_Attention.calculate_mask = calculate_mask_half  # pyrefly: ignore[bad-assignment]
    try:
        sample = torch.zeros((1, 3, TILE, TILE), dtype=torch.float16, device="cuda")
        with torch.no_grad():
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
    finally:
        Adaptive_Spatial_Attention.calculate_mask = original
        del model
        torch.cuda.empty_cache()


def run_fp32_reference(
    report: dict[str, Any],
    paths: list[Path],
    checkpoint: Path,
    tile: int,
    directory: Path,
    nvml: Nvml,
    background: dict[str, float],
) -> None:
    model, state = load_checkpoint(checkpoint)
    if type(model).__name__ != "DAT":
        raise ValueError(f"Unexpected checkpoint class {type(model).__name__}")
    report["model_class"] = type(model).__name__
    report["parameters"] = sum(parameter.numel() for parameter in model.parameters())
    report["state_tensors"] = len(state)
    model.eval().to(device="cuda", dtype=torch.float32)

    warm = torch.zeros((1, 3, tile, tile), dtype=torch.float32, device="cuda")
    torch.cuda.synchronize()
    started = time.perf_counter()
    with torch.inference_mode():
        warm_prediction = model(warm)
    torch.cuda.synchronize()
    report["setup"]["first_call_seconds"] = time.perf_counter() - started
    del warm_prediction
    started = time.perf_counter()
    with torch.inference_mode():
        warm_prediction = model(warm)
    torch.cuda.synchronize()
    report["setup"]["warm_call_seconds"] = time.perf_counter() - started
    del warm_prediction, warm

    for path in paths:
        with Image.open(path) as im:
            rgb = np.ascontiguousarray(np.asarray(im.convert("RGB"), dtype=np.uint8))
        height, width, _ = rgb.shape
        out_h, out_w = height * SCALE, width * SCALE
        page = np.zeros((1, 3, out_h, out_w), dtype=np.float32)
        coords = tile_coordinates(height, width, tile)
        call_seconds: list[float] = []
        latencies: list[dict[str, Any]] = []
        with NvmlSampler(nvml) as memory:
            for tile_index, (top, left, th, tw) in enumerate(coords):
                sample = torch.from_numpy(tile_nchw(rgb, top, left, th, tw, tile)).to(
                    device="cuda", dtype=torch.float32
                )
                torch.cuda.synchronize()
                started = time.perf_counter()
                prediction = model(sample)
                torch.cuda.synchronize()
                elapsed = time.perf_counter() - started
                call_seconds.append(elapsed)
                latencies.append({
                    "image": path.name,
                    "tile_index": tile_index,
                    "top": top,
                    "left": left,
                    "milliseconds": elapsed * 1000,
                    "input_hw": [tile, tile],
                })
                y = prediction[0].detach().to(device="cpu", dtype=torch.float32).numpy()
                page[0, :, top * SCALE : (top + th) * SCALE, left * SCALE : (left + tw) * SCALE] = y[
                    :, : th * SCALE, : tw * SCALE
                ]
                del prediction, sample
        if not np.isfinite(page).all():
            raise ValueError(f"Non-finite FP32 page {path.name}")
        np.save(directory / f"{path.stem}.npy", page)
        save_float_png(page, directory / f"{path.stem}.png")
        vram = memory.report(background["used_mib"])
        vram["peak_above_background_mib"] = vram.pop("peak_above_pre_context_background_mib")
        seconds = sum(call_seconds)
        tile_ms = [item["milliseconds"] for item in latencies]
        row = {
            "image": path.name,
            "height": height,
            "width": width,
            "input_pixels": height * width,
            "real_tiles": len(coords),
            "submitted_tiles": len(coords),
            "batch_inference_seconds": seconds,
            "image_inference_ms": seconds * 1000,
            "batch_input_mpx_per_second": height * width / seconds / 1e6,
            "batch_call_seconds": call_seconds,
            "average_batch1_tile_latency_ms": statistics.mean(tile_ms),
            "median_batch1_tile_latency_ms": statistics.median(tile_ms),
            "batch1_tile_latency": latencies,
            "vram": vram,
            "finite": True,
        }
        report["pages"].append(row)
        print(
            f"  {path.name}: {seconds:.3f}s ({row['batch_input_mpx_per_second']:.3f} MPx/s), "
            f"{row['average_batch1_tile_latency_ms']:.3f}ms/tile",
            flush=True,
        )
        save_report(report, directory)
    report["summary"] = summarize_pages(report["pages"], tiled=False)


def run_native_backend(
    report: dict[str, Any],
    paths: list[Path],
    args: argparse.Namespace,
    tile: int,
    directory: Path,
    fp32_dir: Path,
    nvml: Nvml,
    background: dict[str, float],
) -> None:
    packaged = peek_model(args.native_model)
    if not packaged.supported or getattr(packaged.payload, "checkpoint", None) != report["config"]["checkpoint_sha256"]:
        raise ValueError("Native package does not match checkpoint")
    _, precision = args.backend.split("-", 1)
    options = SessionOptions(
        backend="cuda",
        device_id=0,
        precision=precision,
        cache_dir=args.native_cache_dir,
    )
    started = time.perf_counter()
    session = InferenceSession(args.native_model, options)
    report["setup"]["open_seconds"] = time.perf_counter() - started
    try:
        started = time.perf_counter()
        session.prepare((1, 3, tile, tile))
        report["setup"]["prepare_seconds"] = time.perf_counter() - started
        np_dtype = np.float16 if precision == "fp16" else np.float32
        warm = np.zeros((1, 3, tile, tile), dtype=np_dtype)
        torch.cuda.synchronize()
        started = time.perf_counter()
        session.run(None, {"input": warm})
        torch.cuda.synchronize()
        report["setup"]["warmup_seconds"] = time.perf_counter() - started
        report["setup"]["session_info"] = session.get_session_info()
        report["setup"]["package"] = {
            "weight_bytes": getattr(packaged.payload, "weight_bytes", None),
            "checkpoint": getattr(packaged.payload, "checkpoint", None),
        }
        save_report(report, directory)
        for path in paths:
            with Image.open(path) as im:
                rgb = np.ascontiguousarray(np.asarray(im.convert("RGB"), dtype=np.uint8))
            height, width, _ = rgb.shape
            out_h, out_w = height * SCALE, width * SCALE
            page = np.zeros((1, 3, out_h, out_w), dtype=np.float32)
            coords = tile_coordinates(height, width, tile)
            call_seconds: list[float] = []
            latencies: list[dict[str, Any]] = []
            with NvmlSampler(nvml) as memory:
                for tile_index, (top, left, th, tw) in enumerate(coords):
                    sample = tile_nchw(rgb, top, left, th, tw, tile).astype(np_dtype, copy=False)
                    torch.cuda.synchronize()
                    started = time.perf_counter()
                    output = session.run(None, {"input": sample})[0]
                    torch.cuda.synchronize()
                    elapsed = time.perf_counter() - started
                    call_seconds.append(elapsed)
                    latencies.append({
                        "image": path.name,
                        "tile_index": tile_index,
                        "top": top,
                        "left": left,
                        "milliseconds": elapsed * 1000,
                        "input_hw": [tile, tile],
                    })
                    y = np.asarray(output[0], dtype=np.float32)
                    page[0, :, top * SCALE : (top + th) * SCALE, left * SCALE : (left + tw) * SCALE] = y[
                        :, : th * SCALE, : tw * SCALE
                    ]
                    del output, sample
            vram = memory.report(background["used_mib"])
            vram["peak_above_background_mib"] = vram.pop("peak_above_pre_context_background_mib")
            raw = np.load(fp32_dir / f"{path.stem}.npy", mmap_mode="r")
            seconds = sum(call_seconds)
            tile_ms = [item["milliseconds"] for item in latencies]
            row = {
                "image": path.name,
                "height": height,
                "width": width,
                "input_pixels": height * width,
                "real_tiles": len(coords),
                "submitted_tiles": len(coords),
                "batch_inference_seconds": seconds,
                "image_inference_ms": seconds * 1000,
                "batch_input_mpx_per_second": height * width / seconds / 1e6,
                "batch_call_seconds": call_seconds,
                "average_batch1_tile_latency_ms": statistics.mean(tile_ms),
                "median_batch1_tile_latency_ms": statistics.median(tile_ms),
                "batch1_tile_latency": latencies,
                "vram": vram,
                **comparison(page, raw),
            }
            png = directory / f"{path.stem}.png"
            if row.get("finite"):
                save_float_png(page, png)
                row["ssimulacra2"] = ssimulacra2(fp32_dir / png.name, png)
                row.update(png_psnr_metrics(fp32_dir, path.stem, png))
            report["pages"].append(row)
            print(
                f"  {path.name}: {seconds:.3f}s ({row['batch_input_mpx_per_second']:.3f} MPx/s), "
                f"{row['average_batch1_tile_latency_ms']:.3f}ms/tile, "
                f"PSNR={row.get('psnr_db')}, SSIM2={row.get('ssimulacra2')}",
                flush=True,
            )
            save_report(report, directory)
            if args.tiled:
                with NvmlSampler(nvml) as tiled_memory:
                    started = time.perf_counter()
                    tiled_hwc = session.run_tiled(
                        rgb,
                        tile_size=tile,
                        batch_size=1,
                        overlap=0,
                        tiling="fixed",
                        background="white",
                        output_dtype=np.float32,
                    )
                    tiled_seconds = time.perf_counter() - started
                tiled_vram = tiled_memory.report(background["used_mib"])
                tiled_vram["peak_above_background_mib"] = tiled_vram.pop("peak_above_pre_context_background_mib")
                tiled_nchw = np.ascontiguousarray(tiled_hwc.transpose(2, 0, 1))[None, ...]
                del tiled_hwc
                tiled_row: dict[str, Any] = {
                    "image": path.name,
                    "height": height,
                    "width": width,
                    "input_pixels": height * width,
                    "real_tiles": len(coords),
                    "submitted_tiles": len(coords),
                    "batch_inference_seconds": tiled_seconds,
                    "image_inference_ms": tiled_seconds * 1000,
                    "batch_input_mpx_per_second": height * width / tiled_seconds / 1e6,
                    "total_page_seconds": tiled_seconds,
                    "page_ms": tiled_seconds * 1000,
                    "vram": tiled_vram,
                    **comparison(tiled_nchw, raw),
                }
                tiled_row["tiled_vs_per_tile"] = comparison(tiled_nchw, page)
                tiled_png = directory / f"{path.stem}-tiled.png"
                if tiled_row.get("finite"):
                    save_float_png(tiled_nchw, tiled_png)
                    tiled_row["ssimulacra2"] = ssimulacra2(fp32_dir / f"{path.stem}.png", tiled_png)
                    tiled_row.update(png_psnr_metrics(fp32_dir, path.stem, tiled_png))
                report.setdefault("tiled_pages", []).append(tiled_row)
                print(
                    f"  {path.name} tiled: {tiled_seconds:.3f}s "
                    f"({tiled_row['batch_input_mpx_per_second']:.3f} MPx/s), "
                    f"PSNR={tiled_row.get('psnr_db')}, SSIM2={tiled_row.get('ssimulacra2')}",
                    flush=True,
                )
                save_report(report, directory)
        report["summary"] = summarize_pages(report["pages"], tiled=False)
        if args.tiled and report.get("tiled_pages"):
            report["tiled_summary"] = summarize_pages(report["tiled_pages"], tiled=True)
    finally:
        session.close()


def run_libaji_backend(
    report: dict[str, Any],
    paths: list[Path],
    args: argparse.Namespace,
    tile: int,
    directory: Path,
    fp32_dir: Path,
    nvml: Nvml,
    background: dict[str, float],
) -> None:
    onnx_path = args.onnx.resolve()
    if not onnx_path.is_file():
        onnx_path.parent.mkdir(parents=True, exist_ok=True)
        export_dat2_onnx(args.model, onnx_path)
    report["onnx"] = {"path": str(onnx_path), "sha256": digest(onnx_path)}
    os.add_dll_directory(str(AJI_DIR.resolve()))  # pyrefly: ignore[missing-attribute]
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

    err_buf = ctypes.create_string_buffer(1024)
    cache_dir = directory / "aji-cache"
    cache_dir.mkdir(exist_ok=True)
    cparams = AjiImgCreateParams(
        api_version=1,
        backend=AJI_IMG_CUDA,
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
    model = None
    try:
        # libaji maps overlap <= 0 to its 128 px default; each call below is a
        # single 256x256 tile so the effective tile and output are exact.
        mparams = AjiImgModelParams(
            onnx_path=str(onnx_path).encode(),
            tile_w=tile,
            tile_h=tile,
            overlap=1,
            flags=AJI_IMG_LOAD_EVEN_TILES,
        )
        started = time.perf_counter()
        model = lib.aji_img_load(ctx, ctypes.byref(mparams))
        load_seconds = time.perf_counter() - started
        if not model:
            msg = lib.aji_img_last_error(ctx)
            raise RuntimeError(f"aji_img_load failed: {msg.decode(errors='replace') if msg else 'unknown'}")
        minfo = AjiImgModelInfo()
        lib.aji_img_model_info_get(model, ctypes.byref(minfo))
        report["setup"]["load_seconds"] = load_seconds
        report["setup"]["model_info"] = {
            "scale": minfo.scale,
            "in_channels": minfo.in_channels,
            "out_channels": minfo.out_channels,
            "tile_w": minfo.tile_w,
            "tile_h": minfo.tile_h,
            "overlap": minfo.overlap,
        }

        with Image.open(paths[0]) as im:
            first_rgb = np.ascontiguousarray(np.asarray(im.convert("RGB"), dtype=np.uint8))
        first_tile = tile_u8(first_rgb, 0, 0, min(tile, first_rgb.shape[0]), min(tile, first_rgb.shape[1]), tile)
        first_out = np.empty((tile * SCALE, tile * SCALE, 3), dtype=np.uint8)
        ib = AjiImgBuffer(
            first_tile.shape[1],
            first_tile.shape[0],
            3,
            first_tile.strides[0],
            first_tile.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
        )
        ob = AjiImgBuffer(
            first_out.shape[1],
            first_out.shape[0],
            3,
            first_out.strides[0],
            first_out.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
        )
        started = time.perf_counter()
        rc = lib.aji_img_upscale(model, ctypes.byref(ib), ctypes.byref(ob), None, None)
        report["setup"]["warmup_seconds"] = time.perf_counter() - started
        if rc != 0:
            msg = lib.aji_img_last_error(ctx)
            raise RuntimeError(f"aji_img_upscale warmup failed ({rc}): {msg.decode(errors='replace') if msg else ''}")
        del first_tile, first_out, first_rgb

        out_buf = np.empty((tile * SCALE, tile * SCALE, 3), dtype=np.uint8)
        for path in paths:
            with Image.open(path) as im:
                rgb = np.ascontiguousarray(np.asarray(im.convert("RGB"), dtype=np.uint8))
            height, width, _ = rgb.shape
            out_h, out_w = height * SCALE, width * SCALE
            page = np.zeros((out_h, out_w, 3), dtype=np.uint8)
            coords = tile_coordinates(height, width, tile)
            call_seconds: list[float] = []
            latencies: list[dict[str, Any]] = []
            with NvmlSampler(nvml) as memory:
                for tile_index, (top, left, th, tw) in enumerate(coords):
                    sample = tile_u8(rgb, top, left, th, tw, tile)
                    ib = AjiImgBuffer(
                        sample.shape[1],
                        sample.shape[0],
                        3,
                        sample.strides[0],
                        sample.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
                    )
                    ob = AjiImgBuffer(
                        out_buf.shape[1],
                        out_buf.shape[0],
                        3,
                        out_buf.strides[0],
                        out_buf.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
                    )
                    started = time.perf_counter()
                    rc = lib.aji_img_upscale(model, ctypes.byref(ib), ctypes.byref(ob), None, None)
                    elapsed = time.perf_counter() - started
                    if rc != 0:
                        msg = lib.aji_img_last_error(ctx)
                        raise RuntimeError(
                            f"aji_img_upscale failed ({rc}): {msg.decode(errors='replace') if msg else ''}"
                        )
                    call_seconds.append(elapsed)
                    latencies.append({
                        "image": path.name,
                        "tile_index": tile_index,
                        "top": top,
                        "left": left,
                        "milliseconds": elapsed * 1000,
                        "input_hw": [tile, tile],
                    })
                    page[top * SCALE : (top + th) * SCALE, left * SCALE : (left + tw) * SCALE, :] = out_buf[
                        : th * SCALE, : tw * SCALE, :
                    ]
            vram = memory.report(background["used_mib"])
            vram["peak_above_background_mib"] = vram.pop("peak_above_pre_context_background_mib")
            seconds = sum(call_seconds)
            tile_ms = [item["milliseconds"] for item in latencies]
            row: dict[str, Any] = {
                "image": path.name,
                "height": height,
                "width": width,
                "input_pixels": height * width,
                "real_tiles": len(coords),
                "submitted_tiles": len(coords),
                "batch_inference_seconds": seconds,
                "image_inference_ms": seconds * 1000,
                "batch_input_mpx_per_second": height * width / seconds / 1e6,
                "batch_call_seconds": call_seconds,
                "average_batch1_tile_latency_ms": statistics.mean(tile_ms),
                "median_batch1_tile_latency_ms": statistics.median(tile_ms),
                "batch1_tile_latency": latencies,
                "vram": vram,
                "finite": True,
            }
            png = directory / f"{path.stem}.png"
            Image.fromarray(page, "RGB").save(png)
            row["ssimulacra2"] = ssimulacra2(fp32_dir / png.name, png)
            row.update(png_psnr_metrics(fp32_dir, path.stem, png))
            report["pages"].append(row)
            print(
                f"  {path.name}: {seconds:.3f}s ({row['batch_input_mpx_per_second']:.3f} MPx/s), "
                f"{row['average_batch1_tile_latency_ms']:.3f}ms/tile, "
                f"SSIM2={row['ssimulacra2']:.2f}",
                flush=True,
            )
            save_report(report, directory)
        report["summary"] = summarize_pages(report["pages"], tiled=False)
    finally:
        if model:
            m_ptr = ctypes.c_void_p(model)
            lib.aji_img_release(ctypes.byref(m_ptr))
        c_ptr = ctypes.c_void_p(ctx)
        lib.aji_img_destroy(ctypes.byref(c_ptr))


@torch.inference_mode()
def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("backend", choices=BACKENDS)
    parser.add_argument("--model", type=Path, default=ROOT / DEFAULT_MODEL)
    parser.add_argument("--samples", type=Path, default=ROOT / DEFAULT_SAMPLES)
    parser.add_argument("--native-model", type=Path, default=ROOT / DEFAULT_NATIVE_MODEL)
    parser.add_argument("--native-cache-dir", type=Path)
    parser.add_argument("--onnx", type=Path, default=ROOT / DEFAULT_ONNX)
    parser.add_argument("--tile", type=int, default=TILE)
    parser.add_argument("--tag")
    parser.add_argument("--output", type=Path, default=ROOT / "output/dat2-baselines")
    parser.add_argument("--fp32-dir", type=Path)
    parser.add_argument("--tiled", action="store_true", help="Also measure whole-page native run_tiled")
    parser.add_argument("--force", action="store_true", help="Overwrite an existing FP32 reference report")
    args = parser.parse_args()

    checkpoint = args.model.resolve()
    samples = args.samples.resolve()
    paths = sorted(p for p in samples.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTS)
    if not paths:
        raise SystemExit(f"No images found under {samples}")
    base = args.output.resolve() / "batch-1"
    directory = base / (f"{args.backend}-{args.tag}" if args.tag else args.backend)
    directory.mkdir(parents=True, exist_ok=True)
    fp32_dir = args.fp32_dir.resolve() if args.fp32_dir else base / "fp32"
    reference = args.backend == "fp32"

    os.environ["NVIDIA_TF32_OVERRIDE"] = "0"
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False

    signature: dict[str, Any] = {
        "checkpoint": checkpoint.relative_to(ROOT).as_posix() if checkpoint.is_relative_to(ROOT) else str(checkpoint),
        "checkpoint_sha256": digest(checkpoint),
        "samples": [{"name": p.name, "sha256": digest(p)} for p in paths],
        "tile": args.tile,
        "overlap": 0,
        "batch": 1,
        "scale": SCALE,
        "tiling": "fixed square grid, white-padded right/bottom edges",
    }
    report: dict[str, Any] = {
        "config": signature,
        "backend": args.backend,
        "status": "running",
        "setup": {},
        "pages": [],
        "environment": {
            "python": platform.python_version(),
            "torch": torch.__version__,
            "cuda": torch.version.cuda,
            "cudnn": torch.backends.cudnn.version(),
            "resselt": version("resselt"),
            "onnx": version("onnx"),
            "numpy": version("numpy"),
            "device": torch.cuda.get_device_name(0),
            "vram_bytes": torch.cuda.get_device_properties(0).total_memory,
        },
        "vram": {"free_before_bytes": torch.cuda.mem_get_info()[0]},
    }
    if reference and (directory / "report.json").is_file() and not args.force:
        previous = json.loads((directory / "report.json").read_text(encoding="utf-8"))
        if previous.get("status") == "complete" and previous.get("config") == signature:
            print(f"FP32 reference already complete: {directory / 'report.json'} (use --force to rerun)")
            return
    if not reference:
        ref_report = fp32_dir / "report.json"
        if not ref_report.is_file():
            raise ValueError(f"Missing FP32 reference report: {ref_report}")
        previous = json.loads(ref_report.read_text(encoding="utf-8"))
        if previous.get("status") != "complete" or previous.get("config") != signature:
            raise ValueError("Completed FP32 reference must match checkpoint, inputs, and tiling")

    save_report(report, directory)

    device_uuid = str(torch.cuda.get_device_properties(0).uuid)
    nvml = Nvml(device_uuid if device_uuid.startswith("GPU-") else f"GPU-{device_uuid}")
    background = nvml.read()
    report["vram"]["before_backend_setup"] = background
    try:
        if reference:
            run_fp32_reference(report, paths, checkpoint, args.tile, directory, nvml, background)
        elif args.backend == "libaji":
            run_libaji_backend(report, paths, args, args.tile, directory, fp32_dir, nvml, background)
        else:
            run_native_backend(report, paths, args, args.tile, directory, fp32_dir, nvml, background)
        report["status"] = "complete"
    except Exception as error:
        report.update(status="blocked", error_type=type(error).__name__, error=str(error))
        traceback.print_exc()
    finally:
        report["vram"].update(
            torch_peak_allocated_bytes=torch.cuda.max_memory_allocated(),
            torch_peak_reserved_bytes=torch.cuda.max_memory_reserved(),
            free_after_bytes=torch.cuda.mem_get_info()[0],
        )
        nvml.close()
        save_report(report, directory)
        print(f"{report['status']}: {directory / 'report.json'}", flush=True)
    if report["status"] != "complete":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
