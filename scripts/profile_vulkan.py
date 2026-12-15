"""Profile Vulkan dispatch groups with opt-in Vulkan timestamp queries."""

from __future__ import annotations

import argparse
import json
import statistics
import time
from collections import defaultdict
from pathlib import Path

from benchmark import ROOT, tensor_image
from benchmark_vulkan import parse_vulkan_options
from PIL import Image
from torch.nn import functional

from pemulih_gambar import InferenceSession, SessionOptions


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--image", type=Path, default=ROOT / "samples/input/page-001.jpg")
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--tile", type=int, default=128)
    parser.add_argument("--batch", type=int, default=1)
    parser.add_argument("--precision", choices=("fp32", "mixed", "fp16"), default="mixed")
    parser.add_argument("--runs", type=int, default=5)
    parser.add_argument("--reference", action="store_true")
    parser.add_argument("--host-only", action="store_true", help="Time host calls with GPU timestamps disabled")
    parser.add_argument("--vulkan-option", action="append", default=[], metavar="NAME=0|1")
    args = parser.parse_args()
    if args.runs < 1 or args.tile < 1 or args.batch < 1:
        parser.error("--runs, --tile, and --batch must be positive")
    try:
        kernel_options = parse_vulkan_options(args.vulkan_option)
    except ValueError as error:
        parser.error(str(error))
    if args.reference:
        if kernel_options.get("reference", 1) != 1:
            parser.error("--reference conflicts with reference=0")
        kernel_options["reference"] = 1
    if args.host_only and kernel_options.get("profile"):
        parser.error("--host-only conflicts with profile=1")
    kernel_options.setdefault("profile", int(not args.host_only))
    if kernel_options.get("reference") and args.precision == "fp16":
        parser.error("The reference kernels support mixed and FP32")

    with Image.open(args.image) as image:
        tensor = tensor_image(image)
    crop = tensor[:, :, : args.tile, : args.tile]
    patch = functional.pad(crop, (0, args.tile - crop.shape[-1], 0, args.tile - crop.shape[-2]), mode="replicate")
    sample = patch.repeat(args.batch, 1, 1, 1).numpy()
    options = SessionOptions(
        backend="vulkan",
        device_id=args.device,
        precision=args.precision,
        kernel_options=kernel_options,
    )
    host_ms = []
    groups_ns: dict[str, list[int]] = defaultdict(list)
    valid_runs = 0
    with InferenceSession(args.model, options) as session:
        session.prepare(sample.shape)
        for _ in range(2):
            session.run(None, {"input": sample})
        info = session.get_session_info()
        diagnostics = info["diagnostics"]
        for _ in range(args.runs):
            started = time.perf_counter()
            session.run(None, {"input": sample})
            host_ms.append(1000 * (time.perf_counter() - started))
            diagnostics = session.get_session_info()["diagnostics"]
            if diagnostics.get("gpu_timestamps_valid"):
                valid_runs += 1
                for key, value in diagnostics.items():
                    if key.startswith("gpu_") and key.endswith("_ns"):
                        groups_ns[key[4:-3]].append(value)

    print(
        json.dumps(
            {
                "model": str(args.model),
                "device": info["kernel_message"],
                "batch": args.batch,
                "precision": args.precision,
                "reference": bool(kernel_options.get("reference")),
                "kernel_options": kernel_options,
                "dispatches": diagnostics["dispatches"],
                "host_median_ms": statistics.median(host_ms),
                "timestamps_requested": bool(kernel_options["profile"]),
                "valid_gpu_timestamp_runs": valid_runs,
                "gpu_group_median_ms": {name: statistics.median(times) / 1e6 for name, times in groups_ns.items()},
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
